#version 450

layout(location = 0) in vec3 local_position;
layout(location = 1) in float face_shade;
layout(location = 0) out vec3 vertex_color;

layout(std140, set = 0, binding = 0) uniform Scene {
    mat4 mvp;
    vec4 tint;
} scene;

void main() {
    const vec3 half_extent = vec3(1.50, 0.87, 0.57);
    vec3 position_color = clamp(0.5 + 0.5 * local_position / half_extent, 0.0, 1.0);
    vertex_color = mix(vec3(0.15, 0.24, 0.36), vec3(0.95, 0.85, 1.0), position_color)
                   * face_shade * scene.tint.rgb;
    gl_Position = scene.mvp * vec4(local_position, 1.0);
}
