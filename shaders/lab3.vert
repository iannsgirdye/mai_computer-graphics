#version 450
#extension GL_GOOGLE_include_directive : require
#include "lab3_uniforms.glsl"

layout(location = 0) in vec3 local_position;
layout(location = 1) in vec3 local_normal;
layout(location = 2) in vec2 local_uv;

layout(location = 0) out vec3 world_position;
layout(location = 1) out vec3 world_normal;
layout(location = 2) out vec2 uv;

void main() {
    vec4 world = model.transform * vec4(local_position, 1.0);
    world_position = world.xyz;
    world_normal = mat3(model.normal_transform) * local_normal;

    uv = local_uv;
    gl_Position = scene.view_projection * world;
}
