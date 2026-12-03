#version 450

layout(location = 0) in vec3 fragment_color;
layout(location = 1) in vec3 fragment_normal;

layout(push_constant) uniform PushConstants {
	layout(offset = 0) mat4 mvp;
	layout(offset = 64) mat3 normal_matrix;
	layout(offset = 112) vec4 tint;
} push;

layout(location = 0) out vec4 out_color;

void main() {
	const vec3 light_direction = normalize(vec3(-0.35, 0.8, 0.55));
	const float diffuse = max(dot(normalize(fragment_normal), light_direction), 0.0);
	const float lighting = 0.38 + 0.62 * diffuse;

	const vec3 modulated_color = fragment_color * push.tint.rgb;
	out_color = vec4(modulated_color * lighting, 1.0);
}
