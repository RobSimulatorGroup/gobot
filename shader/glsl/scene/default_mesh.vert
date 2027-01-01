#version 450 core

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec4 a_color;
layout(location = 3) in vec4 a_tangent;
layout(location = 4) in vec2 a_uv;

uniform mat4 u_model;
uniform mat3 u_normal_matrix;
uniform mat4 u_view_projection;

out vec3 v_world_position;
out vec3 v_world_normal;
out vec4 v_color;
out vec4 v_world_tangent;
out vec2 v_uv;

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

void main() {
    vec4 world_position = u_model * vec4(a_position, 1.0);
    v_world_position = world_position.xyz;
    vec3 transformed_normal = u_normal_matrix * a_normal;
    v_world_normal = scale_safe_normalize(transformed_normal, vec3(0.0, 0.0, 1.0));
    v_color = a_color;
    vec3 transformed_tangent = mat3(u_model) * a_tangent.xyz;
    v_world_tangent = vec4(
            scale_safe_normalize(transformed_tangent, vec3(0.0)),
            a_tangent.w);
    v_uv = a_uv;
    gl_Position = u_view_projection * world_position;
}
