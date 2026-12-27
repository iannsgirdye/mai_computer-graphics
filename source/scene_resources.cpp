#include "scene_resources.hpp"

#include <lodepng.h>

#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace graphics::resources {
namespace {

using internal::context;
constexpr VkFormat albedo_format = VK_FORMAT_R8G8B8A8_SRGB;
constexpr VkImageSubresourceRange albedo_subresources{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

} // namespace

void require(VkResult result, const char* operation) {
	if (result != VK_SUCCESS) {
		throw std::runtime_error(std::string(operation) + " (VkResult "
		                         + std::to_string(result) + ")");
	}
}

void createBuffer(Buffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage, MemoryAccess access) {
	const VkBufferCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	VmaAllocationCreateInfo memory{};
	if (access == MemoryAccess::host) {
		memory.usage = VMA_MEMORY_USAGE_AUTO;
		memory.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
	} else {
		memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		memory.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	}
	require(vmaCreateBuffer(context.allocator, &info, &memory,
	                       &buffer.handle, &buffer.allocation, nullptr), "Create buffer");
	buffer.size = size;
}

void destroy(Buffer& buffer) {
	vmaDestroyBuffer(context.allocator, buffer.handle, buffer.allocation);
	buffer = {};
}

void destroy(Texture& texture) {
	vkDestroyImageView(context.device, texture.view, nullptr);
	vmaDestroyImage(context.allocator, texture.image, texture.allocation);
	texture = {};
}

void upload(const Buffer& buffer, const void* data, VkDeviceSize size, VkDeviceSize offset) {
	require(vmaCopyMemoryToAllocation(context.allocator, data, buffer.allocation, offset, size),
	        "Write buffer");
}

TransferBatch::TransferBatch() {
	const VkCommandPoolCreateInfo pool_info{
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	require(vkCreateCommandPool(context.device, &pool_info, nullptr, &pool), "Create upload command pool");

	try {
		const VkCommandBufferAllocateInfo allocate{
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = pool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = 1,
		};
		require(vkAllocateCommandBuffers(context.device, &allocate, &command), "Allocate upload commands");

		const VkCommandBufferBeginInfo begin{
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
			.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
		};
		require(vkBeginCommandBuffer(command, &begin), "Begin upload commands");
	} catch (...) {
		vkDestroyCommandPool(context.device, pool, nullptr);
		throw;
	}
}

TransferBatch::~TransferBatch() {
	vkDestroyCommandPool(context.device, pool, nullptr);
	for (Buffer& buffer : staging_buffers) {
		destroy(buffer);
	}
}

VkBuffer TransferBatch::stage(const void* data, VkDeviceSize size) {
	Buffer& buffer = staging_buffers.emplace_back();
	createBuffer(buffer, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
	upload(buffer, data, size);
	return buffer.handle;
}

void TransferBatch::copyGeometry(Buffer& destination, const void* data, VkDeviceSize size,
                                 VkBufferUsageFlags usage) {
	createBuffer(destination, size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryAccess::device);
	const VkBuffer source = stage(data, size);
	const VkBufferCopy copy{0, 0, size};
	vkCmdCopyBuffer(command, source, destination.handle, 1, &copy);

	const VkBufferMemoryBarrier barrier{
		.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = static_cast<VkAccessFlags>(usage == VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
			? VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT : VK_ACCESS_INDEX_READ_BIT),
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.buffer = destination.handle,
		.size = size,
	};
	vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
	                     0, 0, nullptr, 1, &barrier, 0, nullptr);
}

void TransferBatch::loadTexture(Texture& texture, const std::filesystem::path& path) {
	std::ifstream file(path, std::ios::binary);
	if (!file) {
		throw std::runtime_error("Cannot open texture " + path.string());
	}

	const std::vector<unsigned char> encoded((std::istreambuf_iterator<char>(file)),
	                                         std::istreambuf_iterator<char>());
	std::vector<unsigned char> pixels;
	unsigned width = 0;
	unsigned height = 0;
	const unsigned error = lodepng::decode(pixels, width, height, encoded, LCT_RGBA, 8);
	if (error != 0) {
		throw std::runtime_error("Cannot decode " + path.string() + ": " + lodepng_error_text(error));
	}

	const VkBuffer source = stage(pixels.data(), pixels.size());

	const VkImageCreateInfo image_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = albedo_format,
		.extent = {width, height, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	const VmaAllocationCreateInfo image_memory{
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
		.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
	};
	require(vmaCreateImage(context.allocator, &image_info, &image_memory,
	                      &texture.image, &texture.allocation, nullptr), "Create albedo image");

	const VkImageViewCreateInfo view_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = texture.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = albedo_format,
		.subresourceRange = albedo_subresources,
	};
	require(vkCreateImageView(context.device, &view_info, nullptr, &texture.view), "Create albedo image view");

	VkImageMemoryBarrier barrier{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = texture.image,
		.subresourceRange = albedo_subresources,
	};
	vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &barrier);

	const VkBufferImageCopy copy{
		.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
		.imageExtent = {width, height, 1},
	};
	vkCmdCopyBufferToImage(command, source, texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

	barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void TransferBatch::finish() {
	require(vkEndCommandBuffer(command), "End upload commands");
	const VkSubmitInfo submit{
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &command,
	};
	require(vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE), "Submit resource uploads");
	require(vkQueueWaitIdle(context.graphics_queue), "Wait for resource uploads");
}

VkSampler createTextureSampler() {
	const VkSamplerCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
	};
	VkSampler sampler{};
	require(vkCreateSampler(context.device, &info, nullptr, &sampler), "Create texture sampler");
	return sampler;
}

} // namespace graphics::resources
