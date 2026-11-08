#include <cstdint>
#include <climits>

#include <iostream>
#include <stdexcept>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <imgui.h>
#include <backends/imgui_impl_glfw.h>

#include "graphics_internal.hpp"
#include "application.hpp"

namespace {

constexpr int32_t default_window_width = 1280;
constexpr int32_t default_window_height = 720;

constexpr char default_window_title[] = "Lab 3 - Texture Mapping";

GLFWwindow* glfw_window;

} // namespace

int main(int argc, char* argv[]) {
	int status = EXIT_SUCCESS;
	const auto executable = argc > 0 ? std::filesystem::path{argv[0]} : std::filesystem::path{};
	const auto texture_directory = executable.parent_path() / "textures";

	if (!glfwInit()) {
		std::cerr << "Failed to initialize GLFW\n";
		return EXIT_FAILURE;
	}

	glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

	glfw_window = glfwCreateWindow(default_window_width, default_window_height,
	                               default_window_title, nullptr, nullptr);
	if (glfw_window == nullptr) {
		status = EXIT_FAILURE;
		goto err_null_window;
	}
	glfwSetWindowSizeLimits(glfw_window, 640, 420, GLFW_DONT_CARE, GLFW_DONT_CARE);

	glfwSetFramebufferSizeCallback(glfw_window, [](GLFWwindow*, int width, int height){
		if (width == 0 || height == 0) {
			return;
		}

		graphics::internal::resize(width, height);
	});

	if (ImGui::CreateContext() == nullptr) {
		std::cerr << "Failed to create ImGUI context\n";
		status = EXIT_FAILURE;
		goto err_imgui_init;
	}

	if (!ImGui_ImplGlfw_InitForVulkan(glfw_window, true)) {
		std::cerr << "Failed to initialize ImGUI GLFW backend for Vulkan renderer\n";
		status = EXIT_FAILURE;
		goto err_imgui_glfw_init;
	}

	if (!graphics::internal::initialize(glfw_window)) {
		std::cerr << "Failed to initialize graphics\n";
		status = EXIT_FAILURE;
		goto err_graphics_init;
	}

	if (!application::initialize(texture_directory)) {
		std::cerr << "Failed to initialize application\n";
		status = EXIT_FAILURE;
		goto err_application_init;
	}

	try {
		while (!glfwWindowShouldClose(glfw_window)) {
			glfwPollEvents();
			if (glfwGetWindowAttrib(glfw_window, GLFW_ICONIFIED)) {
				glfwWaitEventsTimeout(0.1);
				continue;
			}

			ImGui_ImplGlfw_NewFrame();
			ImGui::NewFrame();
			application::update(glfwGetTime());
			ImGui::Render();

			const graphics::internal::FrameData frame = graphics::internal::prepare();
			if (frame.command_buffer == VK_NULL_HANDLE || frame.framebuffer == VK_NULL_HANDLE) {
				throw std::runtime_error("Failed to prepare Vulkan frame");
			}
			application::render(frame);
			graphics::internal::submitAndPresent();
		}
	} catch (const std::runtime_error& error) {
		std::cerr << error.what() << '\n';
		status = EXIT_FAILURE;
	}

	application::shutdown();
err_application_init:
	graphics::internal::shutdown();
err_graphics_init:
	ImGui_ImplGlfw_Shutdown();
err_imgui_glfw_init:
	ImGui::DestroyContext();
err_imgui_init:
	glfwDestroyWindow(glfw_window);
err_null_window:
	glfwTerminate();

	return status;
}
