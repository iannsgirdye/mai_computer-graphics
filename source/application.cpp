#include "application.hpp"
#include "scene_resources.hpp"
#include "shadow_map.hpp"

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/matrix.hpp>
#include <glm/vec2.hpp>
#include <imgui.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace application {
namespace {

using graphics::internal::context;
using graphics::resources::Buffer;
using graphics::resources::ShadowMap;
using graphics::resources::Texture;
using graphics::resources::TransferBatch;
using graphics::resources::createBuffer;
using graphics::resources::destroy;
using graphics::resources::require;
using graphics::resources::upload;

// Three independent, non-orthogonal half-edges define a skew parallelepiped.
constexpr glm::vec3 half_x{1.00f, 0.00f, 0.00f};
constexpr glm::vec3 half_y{0.32f, 0.72f, 0.00f};
constexpr glm::vec3 half_z{0.18f, 0.15f, 0.57f};
const std::array corners{
	-half_x - half_y - half_z,  half_x - half_y - half_z,
	 half_x + half_y - half_z, -half_x + half_y - half_z,
	-half_x - half_y + half_z,  half_x - half_y + half_z,
	 half_x + half_y + half_z, -half_x + half_y + half_z,
};
struct Vertex {
	glm::vec3 position;
	glm::vec3 normal;
	glm::vec2 uv;
};

// A corner shared by three faces needs a distinct normal for each face.
constexpr std::array<std::array<uint16_t, 4>, 6> faces{{
	{0, 3, 2, 1}, // -Z
	{4, 5, 6, 7}, // +Z
	{0, 4, 7, 3}, // -X
	{1, 2, 6, 5}, // +X
	{0, 1, 5, 4}, // -Y
	{3, 7, 6, 2}, // +Y
}};
constexpr uint32_t box_index_count = 6 * static_cast<uint32_t>(faces.size());
constexpr uint32_t floor_index_count = 6;

struct ObjectControls {
	glm::vec3 position{0.0f};
	glm::vec3 rotation{0.0f};
	glm::vec3 scale{1.0f};
	float speed = 0.25f;
	float radius = 1.15f;
	float height = 0.55f;
	bool playing = false;
	double animation_phase = 0.0; // Fraction of a complete cycle.
};

struct Camera {
	glm::vec3 position{4.7f, 3.6f, 5.2f};
	float yaw = 42.11f;
	float pitch = -27.16f;
	float fov = 44.0f;
	float orthographic_height = 5.7f;
	int projection = 0;
};

struct ShadowControls {
	float coverage = 11.0f;
	float constant_bias = 1.25f;
	float slope_bias = 2.5f;
	bool enabled = true;
};

struct Material {
	glm::vec3 specular{0.9f};
	float shininess = 32.0f;
	int texture = 0;
};

struct AlbedoTexture {
	const char* label;
	const char* filename;
	Texture image;
	VkDescriptorSet descriptor{};
};

struct LightColor {
	glm::vec3 color{1.0f};
	float intensity = 1.0f;
};

struct PointLight {
	glm::vec3 position{2.8f, 1.5f, 3.0f};
	LightColor color{{1.0f, 0.56f, 0.32f}, 3.0f};
};

struct SpotLight {
	PointLight source{{-2.0f, 2.8f, 3.0f}, {{0.48f, 0.68f, 1.0f}, 8.0f}};
	glm::vec2 rotation{-33.7f, -38.0f}; // Yaw, pitch in degrees.
	float inner_angle = 12.0f;
	float outer_angle = 26.0f;
};

struct alignas(16) SceneUniform {
	glm::mat4 view_projection;
	glm::mat4 light_view_projection;
	glm::vec4 camera_position;
	glm::vec4 view_direction;
	glm::vec4 ambient;
	glm::vec4 sun_direction;
	glm::vec4 sun_color;
	glm::uvec4 light_counts;
	uint32_t shadows_enabled;
	uint32_t padding[3]{};
};

struct alignas(16) ModelUniform {
	glm::mat4 transform;
	glm::mat4 normal_transform;
	glm::vec4 specular;
};

struct SamplingPushConstants {
	float phase;
	uint32_t animated;
};

struct alignas(16) GpuPointLight {
	glm::vec4 position;
	glm::vec4 color;
};

struct alignas(16) GpuSpotLight {
	GpuPointLight source;
	glm::vec4 direction;
	glm::vec4 cone;
};

// Match the std140 uniform blocks and std430 storage-array strides in GLSL.
static_assert(sizeof(SceneUniform) == 240 && offsetof(SceneUniform, light_view_projection) == 64
              && offsetof(SceneUniform, shadows_enabled) == 224);
static_assert(sizeof(ModelUniform) == 144 && offsetof(ModelUniform, specular) == 128);
static_assert(sizeof(SamplingPushConstants) == 8 && offsetof(SamplingPushConstants, animated) == 4);
static_assert(sizeof(GpuPointLight) == 32 && offsetof(GpuPointLight, color) == 16);
static_assert(sizeof(GpuSpotLight) == 64 && offsetof(GpuSpotLight, cone) == 48);

constexpr std::array default_objects{
	ObjectControls{.position = {-1.25f, 0.0f, 0.85f}, .scale = glm::vec3{0.8f}},
	ObjectControls{.position = {1.25f, 0.0f, -0.85f}, .rotation = {0.0f, -22.0f, 0.0f},
	               .scale = glm::vec3{0.8f}},
};
constexpr std::array default_materials{Material{.texture = 0}, Material{.texture = 1}};
constexpr Material floor_material{.specular = glm::vec3{0.035f}, .shininess = 24.0f, .texture = 3};
constexpr std::size_t floor_index = default_objects.size();
constexpr std::size_t scene_model_count = floor_index + 1;
auto objects = default_objects;
auto materials = default_materials;
std::array textures{
	AlbedoTexture{"Ceramic", "ceramic.png", {}},
	AlbedoTexture{"Wood", "wood.png", {}},
	AlbedoTexture{"Grid", "grid.png", {}},
	AlbedoTexture{"Slate", "slate.png", {}},
};
int selected_model = 0;
bool animated_sampling = true;
float sampling_phase = 0.0f;
Camera camera;
ShadowControls shadows;
ShadowMap shadow_map;
LightColor ambient{{0.88f, 0.92f, 1.0f}, 0.16f};
LightColor sun{{1.0f, 0.95f, 0.84f}, 0.85f};
glm::vec2 sun_rotation{38.0f, -50.0f};
std::vector<PointLight> point_lights{PointLight{}};
std::vector<SpotLight> spot_lights{SpotLight{}};
std::vector<GpuPointLight> gpu_points;
std::vector<GpuSpotLight> gpu_spots;
double previous_time = -1.0;
float scene_left_fraction = 0.0f;
Buffer vertex_buffer, index_buffer, scene_buffer, model_buffer, point_buffer, spot_buffer;
VkDeviceSize max_storage_range{};
VkDeviceSize model_stride{};
std::array<VkDescriptorSetLayout, 2> descriptor_layouts{};
VkDescriptorPool descriptor_pool{};
VkDescriptorSet scene_set{};
VkSampler albedo_sampler{};
VkPipelineLayout pipeline_layout{};
VkPipeline pipeline{};
VkPipeline shadow_pipeline{};
constexpr uint32_t point_binding = 1;
constexpr uint32_t spot_binding = 2;
constexpr uint32_t shadow_binding = 3;

void writeBufferDescriptor(VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                           const Buffer& buffer, VkDeviceSize range = VK_WHOLE_SIZE) {
	const VkDescriptorBufferInfo buffer_info{buffer.handle, 0, range};
	const VkWriteDescriptorSet write{
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = set,
		.dstBinding = binding,
		.descriptorCount = 1,
		.descriptorType = type,
		.pBufferInfo = &buffer_info,
	};
	vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
}

void createSceneDescriptors() {
	constexpr VkDescriptorSetLayoutBinding scene_bindings[]{
		{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
		 VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
		{point_binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
		{spot_binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
		{shadow_binding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
	};
	constexpr VkDescriptorSetLayoutBinding material_bindings[]{
		{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1,
		 VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
		{1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
	};
	const VkDescriptorSetLayoutCreateInfo scene_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = static_cast<uint32_t>(std::size(scene_bindings)),
		.pBindings = scene_bindings,
	};
	const VkDescriptorSetLayoutCreateInfo material_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = static_cast<uint32_t>(std::size(material_bindings)),
		.pBindings = material_bindings,
	};
	require(vkCreateDescriptorSetLayout(context.device, &scene_info, nullptr, &descriptor_layouts[0]),
	        "Create scene descriptor layout");
	require(vkCreateDescriptorSetLayout(context.device, &material_info, nullptr, &descriptor_layouts[1]),
	        "Create material descriptor layout");

	constexpr uint32_t texture_count = static_cast<uint32_t>(textures.size());
	constexpr VkDescriptorPoolSize pool_sizes[]{
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, texture_count},
		{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, texture_count + 1},
	};
	const VkDescriptorPoolCreateInfo pool_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1 + texture_count,
		.poolSizeCount = static_cast<uint32_t>(std::size(pool_sizes)),
		.pPoolSizes = pool_sizes,
	};
	require(vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool),
	        "Create descriptor pool");

	std::array<VkDescriptorSetLayout, 1 + texture_count> layouts{};
	layouts.fill(descriptor_layouts[1]);
	layouts[0] = descriptor_layouts[0];
	std::array<VkDescriptorSet, layouts.size()> sets{};
	const VkDescriptorSetAllocateInfo allocate_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = static_cast<uint32_t>(layouts.size()),
		.pSetLayouts = layouts.data(),
	};
	require(vkAllocateDescriptorSets(context.device, &allocate_info, sets.data()), "Allocate descriptor sets");

	scene_set = sets[0];
	writeBufferDescriptor(scene_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, scene_buffer);
	writeBufferDescriptor(scene_set, point_binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, point_buffer);
	writeBufferDescriptor(scene_set, spot_binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, spot_buffer);

	const VkDescriptorImageInfo shadow_info{
		.sampler = shadow_map.sampler,
		.imageView = shadow_map.depth.view,
		.imageLayout = graphics::resources::shadow_read_layout,
	};
	const VkWriteDescriptorSet shadow_write{
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = scene_set,
		.dstBinding = shadow_binding,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.pImageInfo = &shadow_info,
	};
	vkUpdateDescriptorSets(context.device, 1, &shadow_write, 0, nullptr);

	for (std::size_t i = 0; i < textures.size(); ++i) {
		AlbedoTexture& texture = textures[i];
		texture.descriptor = sets[i + 1];

		// A dynamic binding describes one record. The draw call selects the record's offset.
		writeBufferDescriptor(texture.descriptor, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
		                      model_buffer, sizeof(ModelUniform));

		const VkDescriptorImageInfo image_info{
			.sampler = albedo_sampler,
			.imageView = texture.image.view,
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		};
		const VkWriteDescriptorSet write{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = texture.descriptor,
			.dstBinding = 1,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &image_info,
		};
		vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
	}
}
template <typename Light>
void uploadLights(Buffer& buffer, const std::vector<Light>& lights, uint32_t binding) {
	const VkDeviceSize bytes = lights.size() * sizeof(Light);
	if (bytes > buffer.size) {
		const VkDeviceSize max_size = (max_storage_range / sizeof(Light)) * sizeof(Light);
		Buffer replacement{};
		createBuffer(replacement, std::min(max_size, std::max(bytes, buffer.size * 2)),
		             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		writeBufferDescriptor(scene_set, binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, replacement);
		destroy(buffer);
		buffer = replacement;
	}
	if (!lights.empty()) {
		upload(buffer, lights.data(), bytes);
	}
}
struct ShaderModule {
	VkShaderModule handle{};

	template <std::size_t WordCount>
	explicit ShaderModule(const uint32_t (&words)[WordCount]) {
		const VkShaderModuleCreateInfo info{
			.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.codeSize = sizeof(words),
			.pCode = words,
		};
		require(vkCreateShaderModule(context.device, &info, nullptr, &handle),
		        "Create scene shader module");
	}

	ShaderModule(const ShaderModule&) = delete;
	ShaderModule& operator=(const ShaderModule&) = delete;

	~ShaderModule() { vkDestroyShaderModule(context.device, handle, nullptr); }
};

void createPipelines() {
	static constexpr uint32_t vertex_words[] =
#include "lab4.vert.inc"
	;
	static constexpr uint32_t fragment_words[] =
#include "lab4.frag.inc"
	;
	static constexpr uint32_t shadow_words[] =
#include "shadow.vert.inc"
	;
	const ShaderModule vertex{vertex_words};
	const ShaderModule fragment{fragment_words};
	const ShaderModule shadow_vertex{shadow_words};

	const VkPipelineShaderStageCreateInfo stages[]{
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vertex.handle, .pName = "main" },
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fragment.handle, .pName = "main" },
	};
	const VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
	const VkVertexInputAttributeDescription attributes[]{
		{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
		{1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
		{2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)},
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = static_cast<uint32_t>(std::size(attributes)),
		.pVertexAttributeDescriptions = attributes,
	};
	const VkPipelineInputAssemblyStateCreateInfo assembly{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkPipelineViewportStateCreateInfo viewport_state{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo samples{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};
	const VkPipelineColorBlendAttachmentState color_attachment{
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};
	const VkPipelineColorBlendStateCreateInfo blend{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &color_attachment,
	};
	const VkDynamicState dynamic_states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
	const VkPipelineDynamicStateCreateInfo dynamic{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};
	const VkPushConstantRange sampling_range{
		.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		.offset = 0,
		.size = sizeof(SamplingPushConstants),
	};
	const VkPipelineLayoutCreateInfo layout_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = static_cast<uint32_t>(descriptor_layouts.size()),
		.pSetLayouts = descriptor_layouts.data(),
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &sampling_range,
	};
	require(vkCreatePipelineLayout(context.device, &layout_info, nullptr, &pipeline_layout),
	        "Create graphics pipeline layout");

	const VkGraphicsPipelineCreateInfo pipeline_info{
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &samples,
		.pDepthStencilState = &depth,
		.pColorBlendState = &blend,
		.pDynamicState = &dynamic,
		.layout = pipeline_layout,
		.renderPass = context.render_pass,
	};
	require(vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
	                                  nullptr, &pipeline), "Create graphics pipeline");

	const VkPipelineShaderStageCreateInfo shadow_stage{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.module = shadow_vertex.handle,
		.pName = "main",
	};
	const VkPipelineRenderingCreateInfo shadow_format{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = shadow_map.format,
	};
	auto shadow_input = vertex_input;
	shadow_input.vertexAttributeDescriptionCount = 1;

	auto shadow_rasterization = rasterization;
	shadow_rasterization.depthBiasEnable = VK_TRUE;
	const VkPipelineColorBlendStateCreateInfo no_color{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
	};
	constexpr VkDynamicState shadow_states[]{
		VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS,
	};
	const VkPipelineDynamicStateCreateInfo shadow_dynamic{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = static_cast<uint32_t>(std::size(shadow_states)),
		.pDynamicStates = shadow_states,
	};

	auto shadow_info = pipeline_info;
	shadow_info.pNext = &shadow_format;
	shadow_info.stageCount = 1;
	shadow_info.pStages = &shadow_stage;
	shadow_info.pVertexInputState = &shadow_input;
	shadow_info.pRasterizationState = &shadow_rasterization;
	shadow_info.pColorBlendState = &no_color;
	shadow_info.pDynamicState = &shadow_dynamic;
	shadow_info.renderPass = VK_NULL_HANDLE;
	require(vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &shadow_info,
	                                  nullptr, &shadow_pipeline), "Create dynamic shadow graphics pipeline");
}

glm::mat4 yawPitch(float yaw, float pitch) {
	const glm::mat4 yaw_matrix = glm::rotate(glm::mat4{1.0f}, glm::radians(yaw), {0.0f, 1.0f, 0.0f});
	return glm::rotate(yaw_matrix, glm::radians(pitch), {1.0f, 0.0f, 0.0f});
}

glm::vec4 packColor(const LightColor& light) {
	return {light.color, light.intensity};
}

GpuPointLight packPoint(const PointLight& light) {
	return {glm::vec4{light.position, 1.0f}, packColor(light.color)};
}

GpuSpotLight packSpot(const SpotLight& light) {
	return {
		packPoint(light.source),
		-yawPitch(light.rotation.x, light.rotation.y)[2],
		{std::cos(glm::radians(light.inner_angle)), std::cos(glm::radians(light.outer_angle)), 0.0f, 0.0f},
	};
}

glm::mat4 lightViewProjection(const glm::mat4& sun_orientation) {
	constexpr float light_distance = 15.0f;
	const glm::vec3 target{0.0f, -0.4f, 0.0f};
	const glm::vec3 light_position = target + light_distance * glm::vec3{sun_orientation[2]};
	const glm::mat4 view = glm::lookAtRH(light_position, target, glm::vec3{sun_orientation[1]});

	const float half_coverage = 0.5f * shadows.coverage;
	glm::mat4 projection = glm::orthoRH_ZO(-half_coverage, half_coverage,
	                                      -half_coverage, half_coverage, 0.1f, 32.0f);
	projection[1][1] *= -1.0f;
	return projection * view;
}

SceneUniform sceneUniform(float aspect) {
	constexpr float near_plane = 0.1f;
	constexpr float far_plane = 40.0f;
	const float fit = std::min(1.0f, aspect);
	const float half_view = 0.5f * camera.orthographic_height / fit;
	const float fov = 2.0f * std::atan(std::tan(glm::radians(0.5f * camera.fov)) / fit);
	glm::mat4 projection = camera.projection == 0
		? glm::perspectiveRH_ZO(fov, aspect, near_plane, far_plane)
		: glm::orthoRH_ZO(-half_view * aspect, half_view * aspect,
		                  -half_view, half_view, near_plane, far_plane);
	projection[1][1] *= -1.0f;

	const glm::mat4 rotation = yawPitch(camera.yaw, camera.pitch);
	// (T * R)^-1 = R^T * T^-1 for the camera's rigid transform.
	const glm::mat4 view = glm::translate(glm::transpose(rotation), -camera.position);
	const glm::mat4 sun_orientation = yawPitch(sun_rotation.x, sun_rotation.y);
	return {
		projection * view,
		lightViewProjection(sun_orientation),
		glm::vec4{camera.position, camera.projection == 0 ? 0.0f : 1.0f},
		rotation[2],
		packColor(ambient),
		-sun_orientation[2],
		packColor(sun),
		{static_cast<uint32_t>(point_lights.size()), static_cast<uint32_t>(spot_lights.size()), 0, 0},
		shadows.enabled ? 1u : 0u,
	};
}

ModelUniform modelUniform(const ObjectControls& controls, const Material& material) {
	const float phase = static_cast<float>(2.0 * std::numbers::pi * controls.animation_phase);
	// A spatial Lissajous curve with independent 1:2:3 axis frequencies.
	const glm::vec3 offset{
		controls.radius * std::sin(phase),
		controls.height * std::sin(2.0f * phase),
		0.65f * controls.radius * std::sin(3.0f * phase),
	};
	const glm::vec3 angles = glm::radians(controls.rotation);
	glm::mat4 model = glm::translate(glm::mat4{1.0f}, controls.position + offset);
	model = glm::rotate(model, angles.z, {0.0f, 0.0f, 1.0f});
	model = glm::rotate(model, angles.y, {0.0f, 1.0f, 0.0f});
	model = glm::rotate(model, angles.x, {1.0f, 0.0f, 0.0f});
	model = glm::rotate(model, phase, {0.0f, 1.0f, 0.0f});
	model = glm::rotate(model, 0.4f * std::sin(2.0f * phase), {0.0f, 0.0f, 1.0f});
	model = glm::scale(model, controls.scale);

	// Inverse-transpose keeps normals perpendicular under nonuniform scaling.
	return {model, glm::transpose(glm::inverse(model)),
	        glm::vec4{material.specular, material.shininess}};
}

constexpr ImGuiSliderFlags clamp = ImGuiSliderFlags_AlwaysClamp;

void editShadows() {
	ImGui::Checkbox("Sun shadows", &shadows.enabled);
	ImGui::SliderFloat("Coverage", &shadows.coverage, 3.0f, 24.0f, "%.1f units", clamp);

	ImGui::SeparatorText("Depth bias");
	ImGui::SliderFloat("Constant", &shadows.constant_bias, 0.0f, 8.0f, "%.2f", clamp);
	ImGui::SliderFloat("Slope", &shadows.slope_bias, 0.0f, 8.0f, "%.2f", clamp);
	if (ImGui::Button("Reset shadows")) {
		shadows = {};
	}
}

void editCamera() {
	ImGui::Combo("Projection", &camera.projection, "Perspective\0Orthographic\0");
	ImGui::DragFloat3("Position", glm::value_ptr(camera.position), 0.05f, -25.0f, 25.0f, "%.2f", clamp);
	ImGui::SliderFloat("Yaw", &camera.yaw, -180.0f, 180.0f, "%.1f deg", clamp);
	ImGui::SliderFloat("Pitch", &camera.pitch, -89.0f, 89.0f, "%.1f deg", clamp);
	if (camera.projection == 0) {
		ImGui::SliderFloat("Field of view", &camera.fov, 20.0f, 100.0f, "%.1f deg", clamp);
	} else {
		ImGui::SliderFloat("View height", &camera.orthographic_height, 1.0f, 18.0f, "%.2f", clamp);
	}
	if (ImGui::Button("Reset camera")) {
		camera = {};
	}
}

void selectModel() {
	ImGui::Combo("Model", &selected_model, "Parallelepiped A\0Parallelepiped B\0");
}

void editMaterial() {
	selectModel();
	Material& material = materials[selected_model];

	if (ImGui::BeginCombo("Albedo", textures[material.texture].label)) {
		for (std::size_t i = 0; i < textures.size(); ++i) {
			const bool selected = material.texture == static_cast<int>(i);
			if (ImGui::Selectable(textures[i].label, selected)) {
				material.texture = static_cast<int>(i);
			}
			if (selected) {
				ImGui::SetItemDefaultFocus();
			}
		}
		ImGui::EndCombo();
	}

	ImGui::ColorEdit3("Specular", glm::value_ptr(material.specular));
	ImGui::SliderFloat("Shininess", &material.shininess, 1.0f, 256.0f, "%.0f", clamp);

	if (selected_model == 0) {
		ImGui::Checkbox("Animated sampling", &animated_sampling);
	}
	if (ImGui::Button("Reset material")) {
		material = default_materials[selected_model];
		if (selected_model == 0) {
			animated_sampling = true;
		}
	}
}

void editLightColor(LightColor& light, float max_intensity) {
	ImGui::ColorEdit3("Color", glm::value_ptr(light.color));
	ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, max_intensity, "%.2f", clamp);
}

void editDirection(glm::vec2& rotation) {
	ImGui::SliderFloat("Yaw", &rotation.x, -180.0f, 180.0f, "%.1f deg", clamp);
	ImGui::SliderFloat("Pitch", &rotation.y, -90.0f, 90.0f, "%.1f deg", clamp);
}

void editPoint(PointLight& light) {
	ImGui::DragFloat3("Position", glm::value_ptr(light.position), 0.05f, -25.0f, 25.0f, "%.2f", clamp);
	editLightColor(light.color, 40.0f);
}

void editSpot(SpotLight& spot) {
	editPoint(spot.source);
	editDirection(spot.rotation);
	if (ImGui::SliderFloat("Inner cone", &spot.inner_angle, 1.0f, 89.0f, "%.1f deg", clamp)) {
		spot.outer_angle = std::max(spot.outer_angle, spot.inner_angle);
	}
	if (ImGui::SliderFloat("Outer cone", &spot.outer_angle, 1.0f, 89.0f, "%.1f deg", clamp)) {
		spot.inner_angle = std::min(spot.inner_angle, spot.outer_angle);
	}
}

template <typename Light, typename Editor>
void editLightList(std::vector<Light>& lights, const char* label, VkDeviceSize max_count, Editor edit) {
	ImGui::BeginDisabled(lights.size() >= max_count);
	if (ImGui::Button("Add light")) {
		lights.emplace_back();
	}
	ImGui::EndDisabled();
	ImGui::SameLine();
	ImGui::Text("%zu", lights.size());

	for (std::size_t i = 0; i < lights.size(); ++i) {
		ImGui::PushID(static_cast<int>(i));
		bool remove = false;
		if (ImGui::TreeNodeEx("Source", ImGuiTreeNodeFlags_DefaultOpen, "%s %zu", label, i + 1)) {
			edit(lights[i]);
			remove = ImGui::Button("Remove light");
			ImGui::TreePop();
		}
		ImGui::PopID();
		if (remove) {
			lights.erase(lights.begin() + static_cast<std::ptrdiff_t>(i));
			break;
		}
	}
}

void editLighting() {
	if (ImGui::BeginTabBar("Light types")) {
		if (ImGui::BeginTabItem("Ambient / Sun")) {
			ImGui::SeparatorText("Ambient");
			ImGui::PushID("Ambient");
			editLightColor(ambient, 1.0f);
			ImGui::PopID();
			ImGui::SeparatorText("Directional");
			editDirection(sun_rotation);
			editLightColor(sun, 4.0f);
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Point")) {
			editLightList(point_lights, "Point", max_storage_range / sizeof(GpuPointLight), editPoint);
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Spot")) {
			editLightList(spot_lights, "Spot", max_storage_range / sizeof(GpuSpotLight), editSpot);
			ImGui::EndTabItem();
		}
		ImGui::EndTabBar();
	}
}

void editObject() {
	selectModel();
	ObjectControls& controls = objects[selected_model];

	ImGui::DragFloat3("Position", glm::value_ptr(controls.position), 0.03f, -3.0f, 3.0f, "%.2f", clamp);
	ImGui::DragFloat3("Rotation", glm::value_ptr(controls.rotation), 0.8f, -360.0f, 360.0f, "%.0f deg", clamp);
	ImGui::DragFloat3("Scale", glm::value_ptr(controls.scale), 0.02f, 0.2f, 2.5f, "%.2f", clamp);

	ImGui::SeparatorText("Animation");
	if (ImGui::Button(controls.playing ? "Pause" : "Play", {76.0f, 0.0f})) {
		controls.playing = !controls.playing;
	}
	ImGui::SameLine();
	if (ImGui::Button("Restart")) {
		controls.animation_phase = 0.0;
	}
	ImGui::SliderFloat("Speed", &controls.speed, 0.05f, 1.0f, "%.2f cycles/s", clamp);
	ImGui::SliderFloat("Radius", &controls.radius, 0.0f, 2.5f, "%.2f", clamp);
	ImGui::SliderFloat("Height", &controls.height, 0.0f, 1.75f, "%.2f", clamp);
	if (ImGui::Button("Reset object")) {
		controls = default_objects[selected_model];
	}
}

void drawScene(VkCommandBuffer command, bool shade_materials) {
	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(command, 0, 1, &vertex_buffer.handle, &offset);
	vkCmdBindIndexBuffer(command, index_buffer.handle, 0, VK_INDEX_TYPE_UINT16);

	vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
	                        0, 1, &scene_set, 0, nullptr);
	for (std::size_t i = 0; i < scene_model_count; ++i) {
		const bool is_floor = i == floor_index;
		const Material& material = is_floor ? floor_material : materials[i];
		const VkDescriptorSet set = textures[material.texture].descriptor;
		const auto dynamic_offset = static_cast<uint32_t>(i * model_stride);
		vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        1, 1, &set, 1, &dynamic_offset);

		if (shade_materials) {
			const SamplingPushConstants sampling{sampling_phase, i == 0 && animated_sampling ? 1u : 0u};
			vkCmdPushConstants(command, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
			                   0, sizeof(sampling), &sampling);
		}
		vkCmdDrawIndexed(command, is_floor ? floor_index_count : box_index_count,
		                 1, is_floor ? box_index_count : 0, 0, 0);
	}
}

void drawShadowMap(VkCommandBuffer command) {
	constexpr uint32_t size = graphics::resources::shadow_map_size;
	const VkViewport viewport{.width = static_cast<float>(size), .height = static_cast<float>(size),
	                          .maxDepth = 1.0f};
	const VkRect2D scissor{{0, 0}, {size, size}};

	graphics::resources::beginShadowRendering(shadow_map, command);
	vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
	vkCmdSetViewport(command, 0, 1, &viewport);
	vkCmdSetScissor(command, 0, 1, &scissor);
	vkCmdSetDepthBias(command, shadows.constant_bias, 0.0f, shadows.slope_bias);

	drawScene(command, false);
	graphics::resources::endShadowRendering(shadow_map, command);
}

} // namespace

bool initialize(const std::filesystem::path& texture_directory) {
	try {
		constexpr std::size_t box_vertex_count = 4 * faces.size();
		std::array<Vertex, box_vertex_count + 4> vertices{};
		std::array<uint16_t, box_index_count + floor_index_count> indices{};
		constexpr std::array<uint16_t, 6> quad_indices{0, 1, 2, 0, 2, 3};
		constexpr std::array<glm::vec2, 4> quad_uv{{{0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}}};

		for (std::size_t face_index = 0; face_index < faces.size(); ++face_index) {
			const auto& face = faces[face_index];
			const auto first_vertex = static_cast<uint16_t>(4 * face_index);

			const glm::vec3 origin = corners[face[0]];
			const glm::vec3 normal = glm::normalize(glm::cross(corners[face[1]] - origin,
			                                                   corners[face[2]] - origin));

			for (std::size_t corner = 0; corner < face.size(); ++corner) {
				vertices[first_vertex + corner] = {corners[face[corner]], normal, quad_uv[corner]};
			}

			for (std::size_t i = 0; i < quad_indices.size(); ++i) {
				indices[face_index * quad_indices.size() + i] =
					static_cast<uint16_t>(first_vertex + quad_indices[i]);
			}
		}

		constexpr float floor_height = -0.95f;
		constexpr float floor_half_size = 4.5f;
		constexpr glm::vec3 up{0.0f, 1.0f, 0.0f};
		constexpr std::array floor_vertices{
			Vertex{{-floor_half_size, floor_height, floor_half_size}, up, {0.0f, 6.0f}},
			Vertex{{floor_half_size, floor_height, floor_half_size}, up, {6.0f, 6.0f}},
			Vertex{{floor_half_size, floor_height, -floor_half_size}, up, {6.0f, 0.0f}},
			Vertex{{-floor_half_size, floor_height, -floor_half_size}, up, {0.0f, 0.0f}},
		};
		std::copy(floor_vertices.begin(), floor_vertices.end(), vertices.begin() + box_vertex_count);
		for (std::size_t i = 0; i < quad_indices.size(); ++i) {
			indices[box_index_count + i] = static_cast<uint16_t>(box_vertex_count + quad_indices[i]);
		}

		{
			TransferBatch transfer;
			transfer.copyGeometry(vertex_buffer, vertices.data(), sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
			transfer.copyGeometry(index_buffer, indices.data(), sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
			for (AlbedoTexture& texture : textures) {
				transfer.loadTexture(texture.image, texture_directory / texture.filename);
			}
			transfer.finish();
		}
		albedo_sampler = graphics::resources::createTextureSampler();
		graphics::resources::createShadowMap(shadow_map);

		VkPhysicalDeviceProperties properties{};
		vkGetPhysicalDeviceProperties(context.physical_device, &properties);
		max_storage_range = properties.limits.maxStorageBufferRange;
		const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
		model_stride = ((sizeof(ModelUniform) + alignment - 1) / alignment) * alignment;

		createBuffer(scene_buffer, sizeof(SceneUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
		createBuffer(model_buffer, model_stride * scene_model_count, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
		createBuffer(point_buffer, sizeof(GpuPointLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		createBuffer(spot_buffer, sizeof(GpuSpotLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

		createSceneDescriptors();
		createPipelines();
		return true;
	} catch (const std::runtime_error& error) {
		std::cerr << "Lab 4 initialization failed: " << error.what() << '\n';
		shutdown();
		return false;
	}
}

void shutdown() {
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);

	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	for (const VkDescriptorSetLayout layout : descriptor_layouts) {
		vkDestroyDescriptorSetLayout(context.device, layout, nullptr);
	}

	destroy(shadow_map);
	vkDestroySampler(context.device, albedo_sampler, nullptr);
	for (AlbedoTexture& texture : textures) {
		destroy(texture.image);
	}

	destroy(spot_buffer);
	destroy(point_buffer);
	destroy(model_buffer);
	destroy(scene_buffer);
	destroy(index_buffer);
	destroy(vertex_buffer);
}

void update(double time) {
	if (previous_time >= 0.0) {
		for (ObjectControls& controls : objects) {
			if (controls.playing) {
				controls.animation_phase = std::fmod(controls.animation_phase
				                                     + (time - previous_time) * controls.speed, 1.0);
			}
		}
	}
	previous_time = time;
	sampling_phase = static_cast<float>(std::fmod(1.8 * time, 2.0 * std::numbers::pi));

	const ImGuiViewport* viewport = ImGui::GetMainViewport();
	const float width = std::min(334.0f, 0.45f * viewport->WorkSize.x);
	scene_left_fraction = viewport->Size.x > 0.0f
		? std::clamp((width + 20.0f) / viewport->Size.x, 0.0f, 0.55f) : 0.0f;

	ImGui::SetNextWindowPos({viewport->WorkPos.x + 10.0f, viewport->WorkPos.y + 10.0f});
	ImGui::SetNextWindowSize({width, std::max(32.0f, viewport->WorkSize.y - 20.0f)});

	const ImGuiWindowFlags panel_flags = ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
	                                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings;
	if (ImGui::Begin("Shadow Mapping", nullptr, panel_flags)) {
		if (ImGui::BeginTabBar("Scene controls")) {
			if (ImGui::BeginTabItem("Shadows")) {
				editShadows();
				ImGui::EndTabItem();
			}

			if (ImGui::BeginTabItem("Material")) {
				editMaterial();
				ImGui::EndTabItem();
			}

			if (ImGui::BeginTabItem("Camera")) {
				editCamera();
				ImGui::EndTabItem();
			}

			if (ImGui::BeginTabItem("Lights")) {
				editLighting();
				ImGui::EndTabItem();
			}

			if (ImGui::BeginTabItem("Object")) {
				editObject();
				ImGui::EndTabItem();
			}
			ImGui::EndTabBar();
		}
	}
	ImGui::End();
}

void render(const graphics::internal::FrameData& frame) {
	const VkExtent2D extent = context.swapchain_extent;
	const uint32_t left = static_cast<uint32_t>(static_cast<float>(extent.width) * scene_left_fraction);
	const VkRect2D scissor{{static_cast<int32_t>(left), 0}, {extent.width - left, extent.height}};

	const VkViewport viewport{
		.x = static_cast<float>(left),
		.width = static_cast<float>(scissor.extent.width),
		.height = static_cast<float>(scissor.extent.height),
		.maxDepth = 1.0f,
	};

	// prepare() already waited for the single in-flight frame fence.
	const SceneUniform uniform = sceneUniform(viewport.width / viewport.height);
	upload(scene_buffer, &uniform, sizeof(uniform));

	for (std::size_t i = 0; i < objects.size(); ++i) {
		const ModelUniform model = modelUniform(objects[i], materials[i]);
		upload(model_buffer, &model, sizeof(model), i * model_stride);
	}
	const ModelUniform floor{
		glm::mat4{1.0f}, glm::mat4{1.0f}, glm::vec4{floor_material.specular, floor_material.shininess},
	};
	upload(model_buffer, &floor, sizeof(floor), floor_index * model_stride);

	gpu_points.resize(point_lights.size());
	std::transform(point_lights.begin(), point_lights.end(), gpu_points.begin(), packPoint);
	uploadLights(point_buffer, gpu_points, point_binding);

	gpu_spots.resize(spot_lights.size());
	std::transform(spot_lights.begin(), spot_lights.end(), gpu_spots.begin(), packSpot);
	uploadLights(spot_buffer, gpu_spots, spot_binding);

	const VkCommandBufferBeginInfo begin{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	const VkCommandBuffer command = frame.command_buffer;
	require(vkBeginCommandBuffer(command, &begin), "Begin frame commands");

	drawShadowMap(command);

	VkClearValue clear[2]{};
	clear[0].color = {{0.012f, 0.018f, 0.031f, 1.0f}};
	clear[1].depthStencil = {1.0f, 0};

	const VkRenderPassBeginInfo render_pass{
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = frame.framebuffer,
		.renderArea = {{0, 0}, extent},
		.clearValueCount = 2,
		.pClearValues = clear,
	};

	vkCmdBeginRenderPass(command, &render_pass, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	vkCmdSetViewport(command, 0, 1, &viewport);
	vkCmdSetScissor(command, 0, 1, &scissor);

	drawScene(command, true);
	vkCmdEndRenderPass(command);

	require(vkEndCommandBuffer(command), "End frame commands");
}

} // namespace application
