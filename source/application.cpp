#include "application.hpp"

#include <imgui.h>
#include <stdexcept>

namespace application {

	bool initialize() {
		return true;
	}

	void shutdown() {
		auto& context = graphics::internal::context;
		vkQueueWaitIdle(context.graphics_queue);
	}

	void update([[maybe_unused]] double time) {
		ImGui::ShowDemoWindow();
	}

	void render(const graphics::internal::FrameData& fd) {
		const auto& context = graphics::internal::context;

		if (fd.command_buffer == VK_NULL_HANDLE || fd.framebuffer == VK_NULL_HANDLE) {
			throw std::runtime_error("Failed to prepare Vulkan frame");
		}

		const VkCommandBufferBeginInfo begin_info = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
			.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
		};

		if (vkBeginCommandBuffer(fd.command_buffer, &begin_info) != VK_SUCCESS) {
			throw std::runtime_error("Failed to begin Vulkan command buffer");
		}

		VkClearValue clear_values[2]{};
		clear_values[0].color = { { 0.0f, 0.0f, 0.0f, 1.0f } };
		clear_values[1].depthStencil = { 1.0f, 0 };

		const VkRenderPassBeginInfo render_pass_info = {
			.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
			.renderPass = context.render_pass,
			.framebuffer = fd.framebuffer,
			.renderArea = { .extent = context.swapchain_extent },
			.clearValueCount = 2,
			.pClearValues = clear_values,
		};

		vkCmdBeginRenderPass(fd.command_buffer, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);

		// Record scene draw commands here in the following laboratory works.

		vkCmdEndRenderPass(fd.command_buffer);

		if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
			throw std::runtime_error("Failed to end Vulkan command buffer");
		}
	}

} // namespace application