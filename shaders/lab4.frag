#version 450
#extension GL_GOOGLE_include_directive : require
#include "lab4_uniforms.glsl"

layout(set = 0, binding = 3) uniform sampler2DShadow sun_shadow_map;
layout(set = 1, binding = 1) uniform sampler2D albedo_texture;

layout(push_constant) uniform Sampling {
    float phase;
    uint animated;
} sampling;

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
layout(location = 2) in vec2 uv;
layout(location = 3) in vec4 light_clip_position;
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

vec3 sampleAlbedo(vec2 coordinates) {
    if (sampling.animated == 0u) {
        return texture(albedo_texture, coordinates).rgb;
    }

    const float tau = 6.283185307;
    float phase = sampling.phase;
    vec2 wave = 0.045 * vec2(sin(tau * coordinates.y + phase),
                            cos(tau * coordinates.x - phase));
    vec2 drift = 0.085 * vec2(cos(phase), sin(phase));

    vec3 foreground = texture(albedo_texture, coordinates + wave + drift).rgb;
    vec3 overlay = texture(albedo_texture, coordinates - wave - 0.65 * drift).rgb;
    float blend = 0.30 + 0.20 * sin(tau * (coordinates.x + coordinates.y) - phase);
    vec3 modulation = 0.88 + 0.12 * cos(phase + vec3(0.0, 2.1, 4.2));

    return mix(foreground, overlay, blend) * modulation;
}

float sunVisibility(vec4 clip_position) {
    if (scene.shadows_enabled == 0u) {
        return 1.0;
    }

    vec3 light_ndc = clip_position.xyz / clip_position.w;
    vec2 shadow_uv = 0.5 * light_ndc.xy + 0.5;
    if (light_ndc.z <= 0.0 || light_ndc.z >= 1.0
        || any(lessThan(shadow_uv, vec2(0.0))) || any(greaterThan(shadow_uv, vec2(1.0)))) {
        return 1.0;
    }

    // Average depth comparisons over neighboring texels to soften the edge.
    vec2 texel = 1.0 / vec2(textureSize(sun_shadow_map, 0));
    float visibility = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec2 offset = vec2(x, y) * texel;
            visibility += texture(sun_shadow_map, vec3(shadow_uv + offset, light_ndc.z));
        }
    }
    return visibility / 9.0;
}

void main() {
    vec3 normal = normalize(world_normal);
    vec3 view = scene.camera_position.w == 0.0
        ? safeNormalize(scene.camera_position.xyz - world_position)
        : scene.view_direction.xyz;

    vec3 albedo = sampleAlbedo(uv);

    vec3 color = albedo * scene.ambient.rgb * scene.ambient.w;

    color += blinnPhong(normal, view, -scene.sun_direction.xyz, albedo)
             * scene.sun_color.rgb * scene.sun_color.w * sunVisibility(light_clip_position);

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
