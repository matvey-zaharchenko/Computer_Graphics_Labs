#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_texcoord;

layout(std140, set = 0, binding = 0) uniform SceneBuffer {
	mat4 view_projection;
	mat4 light_view_projection;
	vec4 camera_position;
	vec4 ambient_color_intensity;
	vec4 directional_direction;
	vec4 directional_color_intensity;
	vec4 shadow_parameters;
	uvec4 light_counts;
} scene;

layout(std140, set = 1, binding = 0) uniform ModelBuffer {
	mat4 model;
	mat4 normal_matrix;
	vec4 albedo;
	vec4 specular_color;
	vec4 material_parameters;
} model_data;

layout(location = 0) out vec3 world_position;
layout(location = 1) out vec3 world_normal;
layout(location = 2) out vec2 texture_coordinate;

void main() {
	const vec4 world = model_data.model * vec4(in_position, 1.0);
	world_position = world.xyz;
	world_normal = mat3(model_data.normal_matrix) * in_normal;
	texture_coordinate = in_texcoord;
	gl_Position = scene.view_projection * world;
}
