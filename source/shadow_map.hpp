#pragma once

#include "scene_resources.hpp"

namespace graphics::resources {

constexpr uint32_t shadow_map_size = 2048;
constexpr VkImageLayout shadow_read_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

struct ShadowMap {
	Texture depth;
	VkFormat format = VK_FORMAT_UNDEFINED;
	VkSampler sampler{};
	bool readable = false;
};

void createShadowMap(ShadowMap& map);
void destroy(ShadowMap& map);
void beginShadowRendering(ShadowMap& map, VkCommandBuffer command);
void endShadowRendering(ShadowMap& map, VkCommandBuffer command);

} // namespace graphics::resources
