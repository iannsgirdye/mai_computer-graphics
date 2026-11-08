#pragma once

#include "graphics_internal.hpp"

#include <filesystem>
#include <vector>

namespace graphics::resources {

enum class MemoryAccess { host, device };

struct Buffer {
	VkBuffer handle{};
	VmaAllocation allocation{};
	VkDeviceSize size{};
};

struct Texture {
	VkImage image{};
	VmaAllocation allocation{};
	VkImageView view{};
};

void require(VkResult result, const char* operation);
void createBuffer(Buffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage,
                  MemoryAccess access = MemoryAccess::host);
void destroy(Buffer& buffer);
void destroy(Texture& texture);
void upload(const Buffer& buffer, const void* data, VkDeviceSize size, VkDeviceSize offset = 0);

class TransferBatch {
public:
	TransferBatch();
	~TransferBatch();
	TransferBatch(const TransferBatch&) = delete;
	TransferBatch& operator=(const TransferBatch&) = delete;

	void copyGeometry(Buffer& destination, const void* data, VkDeviceSize size, VkBufferUsageFlags usage);
	void loadTexture(Texture& texture, const std::filesystem::path& path);
	void finish();

private:
	VkBuffer stage(const void* data, VkDeviceSize size);

	VkCommandPool pool{};
	VkCommandBuffer command{};
	std::vector<Buffer> staging_buffers;
};

VkSampler createTextureSampler();

} // namespace graphics::resources
