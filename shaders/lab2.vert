#version 450
#extension GL_GOOGLE_include_directive : require
#include "lab2_uniforms.glsl"

layout(location = 0) in vec3 local_position;
layout(location = 1) in vec3 local_normal;

layout(location = 0) out vec3 world_position;
layout(location = 1) out vec3 world_normal;
layout(location = 2) out vec3 vertex_color;

void main() {
    vec4 world = model.transform * vec4(local_position, 1.0);
    world_position = world.xyz;
    world_normal = mat3(model.normal_transform) * local_normal;

    // Keep the procedural gradient from Lab 1 available as a material option.
    const vec3 half_extent = vec3(1.50, 0.87, 0.57);
    vec3 position_color = clamp(0.5 + 0.5 * local_position / half_extent, 0.0, 1.0);
    vertex_color = mix(vec3(0.15, 0.24, 0.36), vec3(0.95, 0.85, 1.0), position_color);
    gl_Position = scene.view_projection * world;
}
