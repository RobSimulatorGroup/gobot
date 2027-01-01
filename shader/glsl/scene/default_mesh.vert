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

void main() {
    vec4 world_position = u_model * vec4(a_position, 1.0);
    v_world_position = world_position.xyz;
    vec3 transformed_normal = u_normal_matrix * a_normal;
    float normal_len2 = dot(transformed_normal, transformed_normal);
    v_world_normal = normal_len2 > 1e-8 && !isinf(normal_len2) && !isnan(normal_len2)
            ? transformed_normal * inversesqrt(normal_len2)
            : vec3(0.0, 0.0, 1.0);
    v_color = a_color;
    vec3 transformed_tangent = mat3(u_model) * a_tangent.xyz;
    float tangent_len2 = dot(transformed_tangent, transformed_tangent);
    v_world_tangent = vec4(
            tangent_len2 > 1e-8 && !isinf(tangent_len2) && !isnan(tangent_len2)
                    ? transformed_tangent * inversesqrt(tangent_len2)
                    : vec3(0.0),
            a_tangent.w);
    v_uv = a_uv;
    gl_Position = u_view_projection * world_position;
}
