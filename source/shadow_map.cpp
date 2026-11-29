#include "shadow_map.hpp"

#include <stdexcept>

namespace graphics::resources {
namespace {

using internal::context;

constexpr VkImageLayout depth_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
constexpr VkImageSubresourceRange depth_range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
constexpr VkPipelineStageFlags depth_stages =
	VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;

} // namespace

void createShadowMap(ShadowMap& map) {
	constexpr VkFormat formats[]{VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM};
	constexpr VkFormatFeatureFlags2 needed =
		VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
		VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;

	for (VkFormat format : formats) {
		VkFormatProperties3 details{.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
		VkFormatProperties2 properties{.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &details};
		vkGetPhysicalDeviceFormatProperties2(context.physical_device, format, &properties);
		if ((details.optimalTilingFeatures & needed) == needed) {
			map.format = format;
			break;
		}
	}
	if (map.format == VK_FORMAT_UNDEFINED) {
		throw std::runtime_error("No supported depth comparison format for the shadow map");
	}

	const VkImageCreateInfo image_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = map.format,
		.extent = {shadow_map_size, shadow_map_size, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo memory{
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
		.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
	};
	require(vmaCreateImage(context.allocator, &image_info, &memory,
	                      &map.depth.image, &map.depth.allocation, nullptr), "Create shadow map");

	const VkImageViewCreateInfo view_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = map.depth.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = map.format,
		.subresourceRange = depth_range,
	};
	require(vkCreateImageView(context.device, &view_info, nullptr, &map.depth.view), "Create shadow map view");

	const VkSamplerCreateInfo sampler_info{
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST,
		.minFilter = VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};
	require(vkCreateSampler(context.device, &sampler_info, nullptr, &map.sampler), "Create comparison sampler");
}

void destroy(ShadowMap& map) {
	vkDestroySampler(context.device, map.sampler, nullptr);
	destroy(map.depth);
	map = {};
}

void beginShadowRendering(ShadowMap& map, VkCommandBuffer command) {
	const VkImageMemoryBarrier barrier{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = map.readable ? VkAccessFlags{VK_ACCESS_SHADER_READ_BIT} : 0u,
		.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.oldLayout = map.readable ? shadow_read_layout : VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = depth_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = map.depth.image,
		.subresourceRange = depth_range,
	};
	const VkPipelineStageFlags prior_stage =
		map.readable ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
	vkCmdPipelineBarrier(command, prior_stage, depth_stages, 0, 0, nullptr, 0, nullptr, 1, &barrier);

	const VkRenderingAttachmentInfo depth{
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = map.depth.view,
		.imageLayout = depth_layout,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = {.depthStencil = {1.0f, 0}},
	};
	const VkRenderingInfo rendering{
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = {{0, 0}, {shadow_map_size, shadow_map_size}},
		.layerCount = 1,
		.pDepthAttachment = &depth,
	};
	vkCmdBeginRendering(command, &rendering);
}

void endShadowRendering(ShadowMap& map, VkCommandBuffer command) {
	vkCmdEndRendering(command);

	const VkImageMemoryBarrier barrier{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		.oldLayout = depth_layout,
		.newLayout = shadow_read_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = map.depth.image,
		.subresourceRange = depth_range,
	};
	vkCmdPipelineBarrier(command, depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &barrier);
	map.readable = true;
}

} // namespace graphics::resources
