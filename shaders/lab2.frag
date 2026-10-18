#version 450
#extension GL_GOOGLE_include_directive : require
#include "lab2_uniforms.glsl"

struct PointLight {
    vec4 position;
    vec4 color;
};

struct SpotLight {
    PointLight source;
    vec4 direction;
    vec4 cone;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight lights[];
} points;

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight lights[];
} spots;

layout(location = 0) in vec3 world_position;
layout(location = 1) in vec3 world_normal;
layout(location = 2) in vec3 vertex_color;
layout(location = 0) out vec4 fragment_color;

vec3 safeNormalize(vec3 value) {
    return value * inversesqrt(max(dot(value, value), 1e-12));
}

vec3 blinnPhong(vec3 normal, vec3 view, vec3 light, vec3 albedo) {
    float diffuse = max(dot(normal, light), 0.0);
    if (diffuse <= 0.0) {
        return vec3(0.0);
    }

    vec3 halfway = safeNormalize(light + view);
    float specular = pow(max(dot(normal, halfway), 0.0), model.specular.w);
    return albedo * diffuse + model.specular.rgb * specular;
}

void main() {
    vec3 normal = normalize(world_normal);
    vec3 view = scene.camera_position.w == 0.0
        ? safeNormalize(scene.camera_position.xyz - world_position)
        : scene.view_direction.xyz;

    vec3 albedo = model.albedo.rgb * mix(vec3(1.0), vertex_color, model.albedo.w);

    vec3 color = albedo * scene.ambient.rgb * scene.ambient.w;

    color += blinnPhong(normal, view, -scene.sun_direction.xyz, albedo)
             * scene.sun_color.rgb * scene.sun_color.w;

    for (uint i = 0; i < scene.light_counts.x; ++i) {
        PointLight point = points.lights[i];
        vec3 displacement = point.position.xyz - world_position;

        // Bound the singularity at the light position.
        float distance_squared = max(dot(displacement, displacement), 1e-4);

        color += blinnPhong(normal, view, safeNormalize(displacement), albedo)
                 * point.color.rgb * (point.color.w / distance_squared);
    }

    for (uint i = 0; i < scene.light_counts.y; ++i) {
        SpotLight spot = spots.lights[i];
        vec3 displacement = spot.source.position.xyz - world_position;
        float distance_squared = max(dot(displacement, displacement), 1e-4);
        vec3 light = safeNormalize(displacement);

        float angle_cos = dot(-light, spot.direction.xyz);
        float cone_weight = spot.cone.x > spot.cone.y
            ? smoothstep(spot.cone.y, spot.cone.x, angle_cos)
            : step(spot.cone.y, angle_cos);

        color += blinnPhong(normal, view, light, albedo)
                 * spot.source.color.rgb * (spot.source.color.w * cone_weight / distance_squared);
    }

    fragment_color = vec4(color, 1.0);
}
