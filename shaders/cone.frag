#version 450

layout(location = 0) in vec3 world_position;
layout(location = 1) in vec3 world_normal;
layout(location = 2) in vec2 texture_coordinate;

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

struct PointLight {
	vec4 position_intensity;
	vec4 color;
};

struct SpotLight {
	vec4 position_intensity;
	vec4 direction_inner_cos;
	vec4 color_outer_cos;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLightBuffer {
	PointLight point_lights[];
} point_buffer;

layout(std430, set = 0, binding = 2) readonly buffer SpotLightBuffer {
	SpotLight spot_lights[];
} spot_buffer;

layout(set = 1, binding = 1) uniform sampler2D albedo_texture;
layout(set = 1, binding = 2) uniform sampler2DShadow shadow_map;

layout(push_constant) uniform TextureControls {
	layout(offset = 0) uint nontrivial_sampling_enabled;
	layout(offset = 4) float time;
	layout(offset = 8) float uv_scale;
	layout(offset = 12) float blend_strength;
	layout(offset = 16) vec4 modulation;
} texture_controls;

layout(location = 0) out vec4 out_color;

float calculateDirectionalShadow(vec3 normal, vec3 light_direction) {
	if (scene.shadow_parameters.x < 0.5) {
		return 1.0;
	}

	const vec4 light_clip =
		scene.light_view_projection * vec4(world_position, 1.0);
	const vec3 projected = light_clip.xyz / light_clip.w;
	const vec2 shadow_uv = projected.xy * 0.5 + vec2(0.5);
	if (shadow_uv.x <= 0.0 || shadow_uv.x >= 1.0 ||
		shadow_uv.y <= 0.0 || shadow_uv.y >= 1.0 ||
		projected.z <= 0.0 || projected.z >= 1.0) {
		return 1.0;
	}

	const float slope_bias =
		scene.shadow_parameters.y
		* max(1.0 - dot(normal, light_direction), 0.15);
	return texture(shadow_map, vec3(shadow_uv, projected.z - slope_bias));
}

vec3 evaluateBlinnPhong(vec3 normal, vec3 view_direction, vec3 light_direction,
						vec3 light_color, float light_intensity, float attenuation,
						vec3 diffuse_albedo, float shininess) {
	const float diffuse_amount = max(dot(normal, light_direction), 0.0);
	if (diffuse_amount <= 0.0 || light_intensity <= 0.0) {
		return vec3(0.0);
	}

	const vec3 half_direction = normalize(light_direction + view_direction);
	const float specular_amount =
		pow(max(dot(normal, half_direction), 0.0), shininess);
	const vec3 diffuse = diffuse_albedo * light_color * diffuse_amount;
	const vec3 specular = model_data.specular_color.rgb
	                    * light_color * specular_amount;
	return (diffuse + specular) * light_intensity * attenuation;
}

void main() {
	const vec3 normal = normalize(world_normal);
	const vec3 view_direction =
		normalize(scene.camera_position.xyz - world_position);
	const vec2 uv = texture_coordinate;

	vec3 sampled_albedo = texture(albedo_texture, uv).rgb;
	if (texture_controls.nontrivial_sampling_enabled != 0u) {
		const float angle = texture_controls.time * 0.45;
		const mat2 rotation = mat2(
			cos(angle), -sin(angle),
			sin(angle),  cos(angle));
		const vec2 rotating_uv =
			rotation * (uv - vec2(0.5)) + vec2(0.5);
		const vec2 scrolling_uv =
			uv * texture_controls.uv_scale
			+ vec2(texture_controls.time * 0.11,
				   -texture_controls.time * 0.07);
		const vec3 second_sample = texture(albedo_texture, scrolling_uv).rgb;
		const vec3 first_sample = texture(albedo_texture, rotating_uv).rgb;
		const float flow = 0.5 + 0.5 * sin(
			texture_controls.time * 1.7
			+ uv.x * 6.2831853 + uv.y * 12.5663706);
		const vec3 animated_sample = mix(first_sample, second_sample, flow);
		const vec3 modulated_sample = animated_sample
			* mix(vec3(1.0), texture_controls.modulation.rgb,
				  texture_controls.modulation.a);
		sampled_albedo = mix(
			sampled_albedo, modulated_sample, texture_controls.blend_strength);
	}

	const vec3 diffuse_albedo = model_data.albedo.rgb * sampled_albedo;
	const float shininess = max(model_data.material_parameters.x, 1.0);

	vec3 color = diffuse_albedo * scene.ambient_color_intensity.rgb
	           * scene.ambient_color_intensity.w;

	const vec3 directional_light =
		normalize(scene.directional_direction.xyz);
	const float directional_shadow =
		calculateDirectionalShadow(normal, directional_light);
	color += evaluateBlinnPhong(
		normal, view_direction, directional_light,
		scene.directional_color_intensity.rgb,
		scene.directional_color_intensity.w, 1.0,
		diffuse_albedo, shininess) * directional_shadow;

	for (uint i = 0u; i < scene.light_counts.x; ++i) {
		const PointLight light = point_buffer.point_lights[i];
		const vec3 light_offset = light.position_intensity.xyz - world_position;
		const float distance_squared = max(dot(light_offset, light_offset), 0.01);
		const float distance = sqrt(distance_squared);
		const vec3 light_direction = light_offset / distance;
		const float attenuation = 1.0 / distance_squared;

		color += evaluateBlinnPhong(
			normal, view_direction, light_direction, light.color.rgb,
			light.position_intensity.w, attenuation,
			diffuse_albedo, shininess);
	}

	for (uint i = 0u; i < scene.light_counts.y; ++i) {
		const SpotLight light = spot_buffer.spot_lights[i];
		const vec3 light_offset = light.position_intensity.xyz - world_position;
		const float distance_squared = max(dot(light_offset, light_offset), 0.01);
		const float distance = sqrt(distance_squared);
		const vec3 light_direction = light_offset / distance;
		const float attenuation = 1.0 / distance_squared;

		const vec3 light_to_fragment = -light_direction;
		const float cosine_from_axis =
			dot(normalize(light.direction_inner_cos.xyz), light_to_fragment);
		const float spot_factor = smoothstep(
			light.color_outer_cos.w,
			light.direction_inner_cos.w,
			cosine_from_axis);

		color += evaluateBlinnPhong(
			normal, view_direction, light_direction, light.color_outer_cos.rgb,
			light.position_intensity.w, attenuation * spot_factor,
			diffuse_albedo, shininess);
	}

	out_color = vec4(color, 1.0);
}
