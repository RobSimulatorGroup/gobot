#version 450 core

in vec3 v_world_position;
in vec3 v_world_normal;
in vec4 v_color;
in vec4 v_world_tangent;
in vec2 v_uv;

layout(location = 0) out vec4 frag_color;
layout(location = 1) out float out_linear_depth;
layout(location = 2) out vec3 out_world_normal;
layout(location = 3) out uint out_instance_id;
layout(location = 4) out uint out_semantic_id;

uniform vec4 u_color;
uniform mat4 u_view;
uniform vec3 u_camera_position;
uniform uint u_instance_id;
uniform uint u_semantic_id;
uniform float u_metallic;
uniform float u_roughness;
uniform float u_specular;
uniform vec3 u_light_direction;
uniform vec3 u_light_color;
uniform float u_light_intensity;
uniform vec3 u_sky_color;
uniform vec3 u_ground_color;
uniform float u_ambient_intensity;
uniform float u_exposure;
uniform float u_normal_scale;
uniform float u_occlusion_strength;
uniform vec3 u_emissive;
uniform int u_alpha_mode;
uniform float u_alpha_cutoff;
uniform bool u_has_albedo_texture;
uniform bool u_has_metallic_roughness_texture;
uniform bool u_has_normal_texture;
uniform bool u_has_occlusion_texture;
uniform bool u_has_emissive_texture;
uniform bool u_has_environment_texture;
uniform sampler2D u_albedo_texture;
uniform sampler2D u_metallic_roughness_texture;
uniform sampler2D u_normal_texture;
uniform sampler2D u_occlusion_texture;
uniform sampler2D u_emissive_texture;
uniform sampler2D u_environment_texture;
uniform mat3 u_environment_rotation;
uniform float u_environment_intensity;
uniform bool u_has_shadow_map;
uniform sampler2D u_shadow_map;
uniform mat4 u_shadow_view_projection;
uniform int u_shadow_light_index;
uniform float u_shadow_bias;
uniform float u_shadow_normal_bias;
uniform vec2 u_shadow_texel_size;
uniform int u_shadow_filter_radius;

const int MAX_LIGHTS = 16;
uniform int u_light_count;
uniform vec4 u_light_position_type[MAX_LIGHTS];
uniform vec4 u_light_direction_range[MAX_LIGHTS];
uniform vec4 u_light_color_intensity[MAX_LIGHTS];
uniform vec2 u_light_spot_cosines[MAX_LIGHTS];

const float PI = 3.14159265359;
const float MAX_SHADER_RADIANCE = 1.0e15;
const float ACES_INPUT_MAX = 1024.0;

vec3 safe_normalize(vec3 v, vec3 fallback) {
    float len2 = dot(v, v);
    return (len2 > 1e-8 && !isinf(len2) && !isnan(len2))
            ? v * inversesqrt(len2)
            : fallback;
}

vec3 scale_safe_normalize(vec3 v, vec3 fallback) {
    if (any(isnan(v)) || any(isinf(v))) {
        return fallback;
    }
    vec3 abs_v = abs(v);
    float max_abs = max(abs_v.x, max(abs_v.y, abs_v.z));
    if (!(max_abs > 0.0) || isinf(max_abs) || isnan(max_abs)) {
        return fallback;
    }
    vec3 scaled = v / max_abs;
    if (any(isnan(scaled)) || any(isinf(scaled))) {
        return fallback;
    }
    float len2 = dot(scaled, scaled);
    if (!(len2 > 0.0) || isinf(len2) || isnan(len2)) {
        return fallback;
    }
    return scaled * inversesqrt(len2);
}

float sanitize_radiance_channel(float c) {
    if (isnan(c) || c <= 0.0) {
        return 0.0;
    }
    if (isinf(c) || c > MAX_SHADER_RADIANCE) {
        return MAX_SHADER_RADIANCE;
    }
    return c;
}

vec3 sanitize_radiance(vec3 v) {
    return vec3(sanitize_radiance_channel(v.x),
                sanitize_radiance_channel(v.y),
                sanitize_radiance_channel(v.z));
}

float safe_expose_channel(float r, float e) {
    if (isnan(r) || isnan(e) || r <= 0.0 || e <= 0.0) {
        return 0.0;
    }
    if (isinf(r) || isinf(e)) {
        return ACES_INPUT_MAX;
    }
    // ACES saturates to exactly 1.0 around x = 7.2417; capping the exposed
    // product at ACES_INPUT_MAX (1024.0) before squaring avoids float32
    // Inf/Inf -> NaN while staying bit-identical for all unsaturated inputs.
    float max_r = ACES_INPUT_MAX / e;
    if (r >= max_r) {
        return ACES_INPUT_MAX;
    }
    return clamp(r * e, 0.0, ACES_INPUT_MAX);
}

vec3 safe_expose_for_aces(vec3 radiance, float exposure) {
    return vec3(safe_expose_channel(radiance.x, exposure),
                safe_expose_channel(radiance.y, exposure),
                safe_expose_channel(radiance.z, exposure));
}

float distribution_ggx(vec3 normal, vec3 half_dir, float roughness) {
    float alpha = roughness * roughness;
    float alpha_squared = alpha * alpha;
    float n_dot_h = max(dot(normal, half_dir), 0.0);
    float denominator = n_dot_h * n_dot_h * (alpha_squared - 1.0) + 1.0;
    return alpha_squared / max(PI * denominator * denominator, 0.0001);
}

float geometry_schlick_ggx(float n_dot_direction, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return n_dot_direction / max(n_dot_direction * (1.0 - k) + k, 0.0001);
}

vec3 fresnel_schlick(float cosine, vec3 f0) {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cosine, 0.0, 1.0), 5.0);
}

vec3 fresnel_schlick_roughness(float cosine, vec3 f0, float roughness) {
    return f0 + (max(vec3(1.0 - roughness), f0) - f0) *
            pow(clamp(1.0 - cosine, 0.0, 1.0), 5.0);
}

float aces_film_channel(float x) {
    if (isnan(x) || x <= 0.0) {
        return 0.0;
    }
    if (isinf(x) || x >= ACES_INPUT_MAX) {
        return 1.0;
    }
    return clamp((x * (2.51 * x + 0.03)) /
                 (x * (2.43 * x + 0.59) + 0.14),
                 0.0,
                 1.0);
}

vec3 aces_film(vec3 color) {
    return vec3(aces_film_channel(color.x),
                aces_film_channel(color.y),
                aces_film_channel(color.z));
}

vec2 direction_to_equirect_uv(vec3 direction) {
    direction = scale_safe_normalize(u_environment_rotation * direction, direction);
    return vec2(atan(direction.y, direction.x) / (2.0 * PI) + 0.5,
                acos(clamp(direction.z, -1.0, 1.0)) / PI);
}

vec3 evaluate_direct_light(vec3 normal,
                           vec3 view_dir,
                           vec3 light_dir,
                           vec3 radiance,
                           vec3 base_color,
                           float metallic,
                           float roughness,
                           float specular_weight) {
    float n_dot_l = max(dot(normal, light_dir), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3(0.0);
    }
    vec3 half_dir = safe_normalize(light_dir + view_dir, normal);
    float n_dot_v = max(dot(normal, view_dir), 0.0);
    float v_dot_h = max(dot(view_dir, half_dir), 0.0);
    vec3 dielectric_f0 = mix(vec3(0.02), vec3(0.08), specular_weight);
    vec3 f0 = mix(dielectric_f0, base_color, metallic);
    vec3 fresnel = fresnel_schlick(v_dot_h, f0);
    float distribution = distribution_ggx(normal, half_dir, roughness);
    float geometry = geometry_schlick_ggx(n_dot_v, roughness) *
                     geometry_schlick_ggx(n_dot_l, roughness);
    vec3 specular = distribution * geometry * fresnel /
                    max(4.0 * n_dot_v * n_dot_l, 0.0001);
    vec3 diffuse_weight = (1.0 - fresnel) * (1.0 - metallic);
    return sanitize_radiance((diffuse_weight * base_color / PI + specular) * radiance * n_dot_l);
}

float evaluate_shadow(vec3 world_position, vec3 normal, vec3 light_dir) {
    if (!u_has_shadow_map) {
        return 1.0;
    }
    vec3 biased_position = world_position + normal * u_shadow_normal_bias +
                           light_dir * u_shadow_bias;
    vec4 light_clip = u_shadow_view_projection * vec4(biased_position, 1.0);
    vec3 shadow_coord = light_clip.xyz / max(abs(light_clip.w), 0.000001);
    shadow_coord = shadow_coord * 0.5 + 0.5;
    if (shadow_coord.x <= 0.0 || shadow_coord.x >= 1.0 ||
        shadow_coord.y <= 0.0 || shadow_coord.y >= 1.0 ||
        shadow_coord.z <= 0.0 || shadow_coord.z >= 1.0) {
        return 1.0;
    }

    float visibility = 0.0;
    int sample_count = 0;
    for (int y = -u_shadow_filter_radius; y <= u_shadow_filter_radius; ++y) {
        for (int x = -u_shadow_filter_radius; x <= u_shadow_filter_radius; ++x) {
            float stored_depth = texture(u_shadow_map,
                                         shadow_coord.xy + vec2(x, y) * u_shadow_texel_size).r;
            visibility += shadow_coord.z <= stored_depth ? 1.0 : 0.0;
            ++sample_count;
        }
    }
    return visibility / max(float(sample_count), 1.0);
}

void main() {
    vec3 normal = safe_normalize(v_world_normal, vec3(0.0, 0.0, 1.0));
    if (!gl_FrontFacing) {
        normal = -normal;
    }
    if (u_has_normal_texture) {
        vec3 ortho_tangent = v_world_tangent.xyz - normal * dot(normal, v_world_tangent.xyz);
        float tangent_len2 = dot(ortho_tangent, ortho_tangent);
        if (tangent_len2 > 1e-8 && !isinf(tangent_len2) && !isnan(tangent_len2)) {
            vec3 tangent = ortho_tangent * inversesqrt(tangent_len2);
            vec3 raw_bitangent = cross(normal, tangent);
            float bitangent_len2 = dot(raw_bitangent, raw_bitangent);
            if (bitangent_len2 > 1e-8 && !isinf(bitangent_len2) && !isnan(bitangent_len2)) {
                float handedness = v_world_tangent.w < 0.0 ? -1.0 : 1.0;
                vec3 bitangent = raw_bitangent * inversesqrt(bitangent_len2) * handedness;
                vec3 tangent_normal = texture(u_normal_texture, v_uv).xyz * 2.0 - 1.0;
                float safe_normal_scale = isnan(u_normal_scale) ? 1.0 : clamp(u_normal_scale, 0.0, 1.0e6);
                tangent_normal.xy *= safe_normal_scale;
                float tn_len2 = dot(tangent_normal, tangent_normal);
                if (tn_len2 > 1e-8 && !isinf(tn_len2) && !isnan(tn_len2)) {
                    vec3 perturbed = mat3(tangent, bitangent, normal) *
                                     (tangent_normal * inversesqrt(tn_len2));
                    normal = safe_normalize(perturbed, normal);
                }
            }
        }
    }
    vec3 view_dir = scale_safe_normalize(u_camera_position - v_world_position, vec3(0.0, 0.0, 1.0));
    vec4 sampled_albedo = vec4(1.0);
    if (u_has_albedo_texture) {
        sampled_albedo = texture(u_albedo_texture, v_uv);
        sampled_albedo.rgb = pow(sanitize_radiance(sampled_albedo.rgb), vec3(2.2));
    }
    vec4 base_color = u_color * v_color * sampled_albedo;
    base_color.rgb = sanitize_radiance(base_color.rgb);
    base_color.a = isnan(base_color.a) ? 1.0 : clamp(base_color.a, 0.0, 1.0);
    if (u_alpha_mode == 1 && base_color.a < u_alpha_cutoff) {
        discard;
    }

    vec4 metallic_roughness = u_has_metallic_roughness_texture
            ? texture(u_metallic_roughness_texture, v_uv)
            : vec4(1.0);
    float roughness = clamp(u_roughness * metallic_roughness.g, 0.04, 1.0);
    float metallic = clamp(u_metallic * metallic_roughness.b, 0.0, 1.0);
    float specular_weight = clamp(u_specular, 0.0, 1.0);

    float n_dot_v = max(dot(normal, view_dir), 0.0);
    vec3 dielectric_f0 = mix(vec3(0.02), vec3(0.08), specular_weight);
    vec3 f0 = mix(dielectric_f0, base_color.rgb, metallic);
    vec3 direct = vec3(0.0);
    for (int i = 0; i < u_light_count; ++i) {
        int light_type = int(u_light_position_type[i].w + 0.5);
        vec3 light_dir;
        float attenuation = 1.0;
        if (light_type == 0) {
            light_dir = safe_normalize(u_light_direction_range[i].xyz, vec3(0.0, 0.0, 1.0));
        } else {
            vec3 to_light = u_light_position_type[i].xyz - v_world_position;
            float distance_to_light = length(to_light);
            if (isnan(distance_to_light) || isinf(distance_to_light)) {
                continue;
            }
            light_dir = to_light / max(distance_to_light, 0.0001);
            float range = max(u_light_direction_range[i].w, 0.001);
            float range_weight = clamp(1.0 - distance_to_light / range, 0.0, 1.0);
            float clamped_dist = min(distance_to_light, 1.0e15);
            attenuation = range_weight * range_weight / max(clamped_dist * clamped_dist, 0.01);
            if (light_type == 2) {
                float cone_cosine = dot(-light_dir,
                                        safe_normalize(u_light_direction_range[i].xyz, vec3(0.0, 0.0, -1.0)));
                attenuation *= smoothstep(u_light_spot_cosines[i].y,
                                          u_light_spot_cosines[i].x,
                                          cone_cosine);
            }
        }
        float safe_light_intensity = sanitize_radiance_channel(u_light_color_intensity[i].a);
        vec3 safe_light_color = sanitize_radiance(u_light_color_intensity[i].rgb);
        vec3 radiance = sanitize_radiance(safe_light_color * (safe_light_intensity * attenuation));
        float visibility = i == u_shadow_light_index
                ? evaluate_shadow(v_world_position, normal, light_dir)
                : 1.0;
        if (visibility > 0.0) {
            direct = sanitize_radiance(direct + visibility * evaluate_direct_light(normal,
                                                                                   view_dir,
                                                                                   light_dir,
                                                                                   radiance,
                                                                                   base_color.rgb,
                                                                                   metallic,
                                                                                   roughness,
                                                                                   specular_weight));
        }
    }

    float sky_mix = clamp(normal.z * 0.5 + 0.5, 0.0, 1.0);
    vec3 environment_color = sanitize_radiance(mix(u_ground_color, u_sky_color, sky_mix));
    vec3 environment_specular_color = environment_color;
    if (u_has_environment_texture) {
        float safe_env_intensity = sanitize_radiance_channel(u_environment_intensity);
        environment_color = sanitize_radiance(
                sanitize_radiance(texture(u_environment_texture,
                                          direction_to_equirect_uv(normal)).rgb) * safe_env_intensity);
        vec3 reflection = reflect(-view_dir, normal);
        environment_specular_color = sanitize_radiance(
                sanitize_radiance(texture(u_environment_texture,
                                          direction_to_equirect_uv(reflection)).rgb) * safe_env_intensity);
    }
    vec3 environment_fresnel = fresnel_schlick_roughness(n_dot_v, f0, roughness);
    vec3 ambient_diffuse = (1.0 - environment_fresnel) *
                           (1.0 - metallic) * base_color.rgb;
    vec3 ambient_specular = environment_fresnel * mix(0.08, 0.32, 1.0 - roughness);
    float occlusion = u_has_occlusion_texture
            ? clamp(mix(1.0, texture(u_occlusion_texture, v_uv).r, u_occlusion_strength), 0.0, 1.0)
            : 1.0;
    float safe_ambient_intensity = sanitize_radiance_channel(u_ambient_intensity);
    vec3 ambient_raw = sanitize_radiance(ambient_diffuse * environment_color +
                                         ambient_specular * environment_specular_color);
    vec3 ambient = sanitize_radiance(ambient_raw * safe_ambient_intensity) * occlusion;

    vec3 emissive = sanitize_radiance(u_emissive);
    if (u_has_emissive_texture) {
        vec3 sampled_emissive = sanitize_radiance(texture(u_emissive_texture, v_uv).rgb);
        emissive = sanitize_radiance(emissive * sanitize_radiance(pow(sampled_emissive, vec3(2.2))));
    }

    vec3 total_radiance = sanitize_radiance(ambient + direct + emissive);
    vec3 mapped = aces_film(safe_expose_for_aces(total_radiance, u_exposure));
    vec3 display_color = pow(clamp(mapped, 0.0, 1.0), vec3(1.0 / 2.2));
    frag_color = vec4(display_color, base_color.a);
    out_linear_depth = max(-(u_view * vec4(v_world_position, 1.0)).z, 0.0);
    out_world_normal = normal;
    out_instance_id = u_instance_id;
    out_semantic_id = u_semantic_id;
}
