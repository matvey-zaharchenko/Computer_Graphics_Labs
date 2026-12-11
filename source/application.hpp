#pragma once

#include <vector>

#include "graphics_internal.hpp"

namespace application {

enum class ProjectionMode : int {
	Perspective = 0,
	Orthographic = 1,
};

struct PointLightSettings {
	float position[3] = {2.5f, 2.5f, 2.0f};
	float color[3] = {1.0f, 0.55f, 0.25f};
	float intensity = 3.0f;
};

struct SpotLightSettings {
	float position[3] = {-3.0f, 4.5f, 2.5f};
	float direction[3] = {0.35f, -1.0f, -0.3f};
	float color[3] = {0.35f, 0.65f, 1.0f};
	float intensity = 7.0f;
	float inner_angle_degrees = 16.0f;
	float outer_angle_degrees = 28.0f;
};

struct LabSettings {
	ProjectionMode projection = ProjectionMode::Perspective;

	float perspective_fov_degrees = 50.0f;
	float orthographic_height = 8.0f;
	float near_plane = 0.1f;
	float far_plane = 100.0f;

	float camera_position[3] = {0.0f, 3.0f, 8.0f};
	float camera_yaw_degrees = -90.0f;
	float camera_pitch_degrees = -20.0f;

	float position[3] = {0.0f, 0.0f, 0.0f};
	float rotation_degrees[3] = {0.0f, 0.0f, 0.0f};
	float scale[3] = {1.0f, 1.0f, 1.0f};

	float ambient_color[3] = {0.12f, 0.14f, 0.20f};
	float ambient_intensity = 0.45f;

	float directional_direction[3] = {-0.45f, 0.80f, 0.55f};
	float directional_color[3] = {1.0f, 0.95f, 0.85f};
	float directional_intensity = 1.15f;

	float material_albedo[3] = {0.88f, 0.90f, 0.95f};
	float material_specular[3] = {1.0f, 0.95f, 0.85f};
	float material_shininess = 48.0f;

	int selected_texture = 0;
	bool nontrivial_sampling_enabled = true;
	float nontrivial_uv_scale = 2.0f;
	float nontrivial_blend = 0.65f;
	float nontrivial_tint[3] = {1.0f, 0.65f, 0.35f};
	double texture_time = 0.0;

	bool shadows_enabled = true;
	float shadow_orthographic_size = 6.0f;
	float shadow_depth_bias = 0.0015f;
	int selected_floor_texture = 0;

	std::vector<PointLightSettings> point_lights = {PointLightSettings{}};
	std::vector<SpotLightSettings> spot_lights = {SpotLightSettings{}};

	bool animation_playing = true;
	float animation_speed = 0.8f;
	float orbit_radius = 2.4f;
	float vertical_amplitude = 0.75f;
	float vertical_frequency = 2.0f;
	float rotation_amplitude_degrees = 25.0f;
	float spin_speed_degrees = 55.0f;
	float path_phase_degrees = 0.0f;
	double animation_time = 0.0;
};

bool initialize();
void shutdown();

void update(double time);
void render(const graphics::internal::FrameData& fd);

} // namespace application
