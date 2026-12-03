#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 in_color;

layout(push_constant) uniform PushConstants {
	layout(offset = 0) mat4 mvp;
	layout(offset = 64) mat3 normal_matrix;
	layout(offset = 112) vec4 tint;
} push;

layout(location = 0) out vec3 fragment_color;
layout(location = 1) out vec3 fragment_normal;

void main() {
	gl_Position = push.mvp * vec4(in_position, 1.0);
	fragment_color = in_color;
	fragment_normal = normalize(push.normal_matrix * in_normal);
}
