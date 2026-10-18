layout(std140, set = 0, binding = 0) uniform Scene {
    mat4 view_projection;
    vec4 camera_position;
    vec4 view_direction;
    vec4 ambient;
    vec4 sun_direction;
    vec4 sun_color;
    uvec4 light_counts;
} scene;

layout(std140, set = 1, binding = 0) uniform Model {
    mat4 transform;
    mat4 normal_transform;
    vec4 albedo;
    vec4 specular;
} model;
