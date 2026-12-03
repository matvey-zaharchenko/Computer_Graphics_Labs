#pragma once

#include "graphics_internal.hpp"

namespace application {

enum class ProjectionMode : int {
	Perspective = 0,
	Orthographic = 1,
};

struct LabSettings {
	ProjectionMode projection = ProjectionMode::Perspective;

	float perspective_fov_degrees = 50.0f;
	float orthographic_height = 8.0f;
	float near_plane = 0.1f;
	float far_plane = 100.0f;

	float position[3] = {0.0f, 0.0f, 0.0f};
	float rotation_degrees[3] = {0.0f, 0.0f, 0.0f};
	float scale[3] = {1.0f, 1.0f, 1.0f};

	float model_tint[3] = {1.0f, 1.0f, 1.0f};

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
