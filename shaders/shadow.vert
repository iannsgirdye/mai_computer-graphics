#version 450
#extension GL_GOOGLE_include_directive : require
#include "lab4_uniforms.glsl"

layout(location = 0) in vec3 local_position;

void main() {
    gl_Position = scene.light_view_projection * model.transform * vec4(local_position, 1.0);
}
