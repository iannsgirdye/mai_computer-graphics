#include "application.hpp"

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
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

namespace application {
namespace {

using graphics::internal::context;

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
struct Face {
	std::array<uint16_t, 4> corners;
	float shade;
};

struct Vertex {
	glm::vec3 position;
	float face_shade;
};

// Each face keeps its own vertices so the procedural gradient has a clear crease.
constexpr std::array faces{
	Face{{0, 3, 2, 1}, 0.72f}, // -Z
	Face{{4, 5, 6, 7}, 0.88f}, // +Z
	Face{{0, 4, 7, 3}, 0.64f}, // -X
	Face{{1, 2, 6, 5}, 0.58f}, // +X
	Face{{0, 1, 5, 4}, 0.53f}, // -Y
	Face{{3, 7, 6, 2}, 1.00f}, // +Y
};
constexpr uint32_t index_count = 6 * static_cast<uint32_t>(faces.size());

struct Controls {
	glm::vec3 position{0.0f};
	glm::vec3 rotation{0.0f};
	glm::vec3 scale{1.0f};
	glm::vec3 tint{1.0f};
	float speed = 0.25f;
	float radius = 1.15f;
	float height = 0.55f;
	int projection = 0;
	bool playing = false;
};

struct alignas(16) SceneUniform {
	glm::mat4 mvp;
	glm::vec4 tint;
};
static_assert(offsetof(SceneUniform, tint) == 64 && sizeof(SceneUniform) == 80);

struct Buffer {
	VkBuffer handle{};
	VmaAllocation allocation{};
};

Controls controls;
double previous_time = -1.0;
double animation_phase = 0.0; // Fraction of a complete cycle.
float scene_left_fraction = 0.0f;
Buffer vertex_buffer, index_buffer, scene_buffer;
VkDescriptorSetLayout scene_layout{};
VkDescriptorPool descriptor_pool{};
VkDescriptorSet scene_set{};
VkPipelineLayout pipeline_layout{};
VkPipeline pipeline{};

void require(VkResult result, const char* operation) {
	if (result != VK_SUCCESS) {
		throw std::runtime_error(std::string(operation) + " (VkResult "
		                         + std::to_string(result) + ")");
	}
}

void createBuffer(Buffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage) {
	const VkBufferCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo memory{
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};
	require(vmaCreateBuffer(context.allocator, &info, &memory,
	                       &buffer.handle, &buffer.allocation, nullptr),
	        "Create scene buffer");
}

void upload(const Buffer& buffer, const void* data, VkDeviceSize size) {
	require(vmaCopyMemoryToAllocation(context.allocator, data, buffer.allocation, 0, size),
	        "Write scene buffer");
}

void createSceneDescriptors() {
	const VkDescriptorSetLayoutBinding uniform_binding{
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
	};
	const VkDescriptorSetLayoutCreateInfo layout_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &uniform_binding,
	};
	require(vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr, &scene_layout),
	        "Create scene descriptor layout");

	const VkDescriptorPoolSize uniform_pool{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
	const VkDescriptorPoolCreateInfo pool_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = 1,
		.pPoolSizes = &uniform_pool,
	};
	require(vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool),
	        "Create scene descriptor pool");

	const VkDescriptorSetAllocateInfo allocate_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &scene_layout,
	};
	require(vkAllocateDescriptorSets(context.device, &allocate_info, &scene_set),
	        "Allocate scene descriptor set");

	const VkDescriptorBufferInfo buffer_info{scene_buffer.handle, 0, sizeof(SceneUniform)};
	const VkWriteDescriptorSet write{
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = scene_set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &buffer_info,
	};
	vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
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

void createPipeline() {
	static constexpr uint32_t vertex_words[] =
#include "lab1.vert.inc"
	;
	static constexpr uint32_t fragment_words[] =
#include "lab1.frag.inc"
	;
	const ShaderModule vertex{vertex_words};
	const ShaderModule fragment{fragment_words};

	const VkPipelineShaderStageCreateInfo stages[]{
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vertex.handle, .pName = "main" },
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fragment.handle, .pName = "main" },
	};
	const VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
	const VkVertexInputAttributeDescription attributes[]{
		{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
		{1, 0, VK_FORMAT_R32_SFLOAT, offsetof(Vertex, face_shade)},
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 2,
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
	const VkPipelineLayoutCreateInfo layout_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &scene_layout,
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
}

SceneUniform sceneUniform(float aspect) {
	constexpr float near_plane = 0.1f;
	constexpr float far_plane = 40.0f;
	const float fit = std::min(1.0f, aspect);
	const float half_view = 2.85f / fit;
	const float fov = 2.0f * std::atan(std::tan(glm::radians(22.0f)) / fit);
	glm::mat4 projection = controls.projection == 0
		? glm::perspectiveRH_ZO(fov, aspect, near_plane, far_plane)
		: glm::orthoRH_ZO(-half_view * aspect, half_view * aspect,
		                  -half_view, half_view, near_plane, far_plane);
	projection[1][1] *= -1.0f;

	const glm::mat4 view = glm::lookAtRH(glm::vec3{4.7f, 3.6f, 5.2f},
	                                     glm::vec3{0.0f}, glm::vec3{0.0f, 1.0f, 0.0f});
	const float phase = static_cast<float>(2.0 * std::numbers::pi * animation_phase);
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

	return {projection * view * model, glm::vec4{controls.tint, 1.0f}};
}

} // namespace

bool initialize() {
	try {
		std::array<Vertex, 4 * faces.size()> vertices{};
		std::array<uint16_t, index_count> indices{};
		constexpr std::array<uint16_t, 6> quad_indices{0, 1, 2, 0, 2, 3};
		for (std::size_t face_index = 0; face_index < faces.size(); ++face_index) {
			const Face& face = faces[face_index];
			const auto first_vertex = static_cast<uint16_t>(4 * face_index);
			for (std::size_t corner = 0; corner < face.corners.size(); ++corner) {
				vertices[first_vertex + corner] = {corners[face.corners[corner]], face.shade};
			}
			for (std::size_t i = 0; i < quad_indices.size(); ++i) {
				indices[face_index * quad_indices.size() + i] =
					static_cast<uint16_t>(first_vertex + quad_indices[i]);
			}
		}
		createBuffer(vertex_buffer, sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
		upload(vertex_buffer, vertices.data(), sizeof(vertices));
		createBuffer(index_buffer, sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
		upload(index_buffer, indices.data(), sizeof(indices));
		createBuffer(scene_buffer, sizeof(SceneUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
		createSceneDescriptors();
		createPipeline();
		return true;
	} catch (const std::runtime_error& error) {
		std::cerr << "Lab 1 initialization failed: " << error.what() << '\n';
		shutdown();
		return false;
	}
}

void shutdown() {
	vkQueueWaitIdle(context.graphics_queue);
	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, scene_layout, nullptr);
	vmaDestroyBuffer(context.allocator, scene_buffer.handle, scene_buffer.allocation);
	vmaDestroyBuffer(context.allocator, index_buffer.handle, index_buffer.allocation);
	vmaDestroyBuffer(context.allocator, vertex_buffer.handle, vertex_buffer.allocation);
}

void update(double time) {
	if (controls.playing && previous_time >= 0.0) {
		animation_phase = std::fmod(animation_phase + (time - previous_time) * controls.speed, 1.0);
	}
	previous_time = time;

	const ImGuiViewport* viewport = ImGui::GetMainViewport();
	const float width = std::min(334.0f, 0.45f * viewport->WorkSize.x);
	scene_left_fraction = viewport->Size.x > 0.0f
		? std::clamp((width + 20.0f) / viewport->Size.x, 0.0f, 0.55f) : 0.0f;

	ImGui::SetNextWindowPos({viewport->WorkPos.x + 10.0f, viewport->WorkPos.y + 10.0f});
	ImGui::SetNextWindowSize({width, std::max(32.0f, viewport->WorkSize.y - 20.0f)});
	const ImGuiWindowFlags panel_flags = ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
	                                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings;
	if (ImGui::Begin("Parallelepiped controls", nullptr, panel_flags)) {
		ImGui::SeparatorText("Projection");
		ImGui::Combo("Mode", &controls.projection, "Perspective\0Orthographic\0");

		ImGui::SeparatorText("Transform");
		constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
		ImGui::DragFloat3("Position", glm::value_ptr(controls.position), 0.03f, -3.0f, 3.0f, "%.2f", clamp);
		ImGui::DragFloat3("Rotation", glm::value_ptr(controls.rotation), 0.8f, -360.0f, 360.0f, "%.0f deg", clamp);
		ImGui::DragFloat3("Scale", glm::value_ptr(controls.scale), 0.02f, 0.2f, 2.5f, "%.2f", clamp);

		ImGui::SeparatorText("Animation");
		if (ImGui::Button(controls.playing ? "Pause" : "Play", {76.0f, 0.0f})) {
			controls.playing = !controls.playing;
		}
		ImGui::SameLine();
		if (ImGui::Button("Restart")) {
			animation_phase = 0.0;
		}
		ImGui::SliderFloat("Speed", &controls.speed, 0.05f, 1.0f, "%.2f cycles/s", clamp);
		ImGui::SliderFloat("Radius", &controls.radius, 0.0f, 2.5f, "%.2f", clamp);
		ImGui::SliderFloat("Height", &controls.height, 0.0f, 1.75f, "%.2f", clamp);

		ImGui::SeparatorText("Color");
		ImGui::ColorEdit3("Tint", glm::value_ptr(controls.tint));
		ImGui::Spacing();
		if (ImGui::Button("Reset scene")) {
			controls = {};
			animation_phase = 0.0;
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

	const VkCommandBufferBeginInfo begin{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	const VkCommandBuffer command = frame.command_buffer;
	require(vkBeginCommandBuffer(command, &begin), "Begin frame commands");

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
	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(command, 0, 1, &vertex_buffer.handle, &offset);
	vkCmdBindIndexBuffer(command, index_buffer.handle, 0, VK_INDEX_TYPE_UINT16);
	vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
	                        0, 1, &scene_set, 0, nullptr);
	vkCmdDrawIndexed(command, index_count, 1, 0, 0, 0);
	vkCmdEndRenderPass(command);

	require(vkEndCommandBuffer(command), "End frame commands");
}

} // namespace application
