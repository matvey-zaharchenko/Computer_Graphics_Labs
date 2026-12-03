#include "application.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include <imgui.h>

namespace application {

namespace {

constexpr uint32_t cone_segment_count = 48;
constexpr float cone_radius = 1.0f;
constexpr float cone_height = 2.0f;
constexpr float cone_half_height = cone_height * 0.5f;
constexpr float pi = 3.14159265358979323846f;
constexpr float degrees_to_radians = pi / 180.0f;
constexpr float tau = 2.0f * pi;

struct Vec3 {
	float x;
	float y;
	float z;
};

struct Mat4 {
	std::array<float, 16> values{};

	float& operator()(int row, int column) {
		return values[static_cast<size_t>(column * 4 + row)];
	}

	float operator()(int row, int column) const {
		return values[static_cast<size_t>(column * 4 + row)];
	}
};

struct Vertex {
	float position[3];
	float normal[3];
	float color[3];
};

struct PushConstants {
	alignas(16) std::array<float, 16> mvp{};
	struct {
		alignas(16) std::array<float, 4> column[3]{};
	} normal{};
	alignas(16) std::array<float, 4> tint{1.0f, 1.0f, 1.0f, 1.0f};
};

struct AnimationPose {
	Vec3 offset;
	Vec3 rotation_degrees;
};

static_assert(sizeof(Vertex) == sizeof(float) * 9);
static_assert(sizeof(PushConstants) <= 128);

LabSettings settings;

VkBuffer cone_vertex_buffer = VK_NULL_HANDLE;
VmaAllocation cone_vertex_allocation = VK_NULL_HANDLE;
VkPipelineLayout cone_pipeline_layout = VK_NULL_HANDLE;
VkPipeline cone_pipeline = VK_NULL_HANDLE;
uint32_t cone_vertex_count = 0;

double previous_update_time = 0.0;
bool update_clock_initialized = false;

Vec3 operator+(Vec3 lhs, Vec3 rhs) {
	return {lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z};
}

Vec3 operator-(Vec3 lhs, Vec3 rhs) {
	return {lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z};
}

Vec3 operator*(Vec3 value, float scalar) {
	return {value.x * scalar, value.y * scalar, value.z * scalar};
}

float dot(Vec3 lhs, Vec3 rhs) {
	return lhs.x * rhs.x + lhs.y * rhs.y + lhs.z * rhs.z;
}

Vec3 cross(Vec3 lhs, Vec3 rhs) {
	return {
		lhs.y * rhs.z - lhs.z * rhs.y,
		lhs.z * rhs.x - lhs.x * rhs.z,
		lhs.x * rhs.y - lhs.y * rhs.x,
	};
}

Vec3 normalize(Vec3 value) {
	const float length = std::sqrt(dot(value, value));
	if (length <= 1.0e-8f) {
		return {0.0f, 0.0f, 0.0f};
	}
	return value * (1.0f / length);
}

Mat4 identityMatrix() {
	Mat4 result;
	result(0, 0) = 1.0f;
	result(1, 1) = 1.0f;
	result(2, 2) = 1.0f;
	result(3, 3) = 1.0f;
	return result;
}

Mat4 multiply(const Mat4& lhs, const Mat4& rhs) {
	Mat4 result;
	for (int column = 0; column < 4; ++column) {
		for (int row = 0; row < 4; ++row) {
			float value = 0.0f;
			for (int k = 0; k < 4; ++k) {
				value += lhs(row, k) * rhs(k, column);
			}
			result(row, column) = value;
		}
	}
	return result;
}

Mat4 translationMatrix(Vec3 translation) {
	Mat4 result = identityMatrix();
	result(0, 3) = translation.x;
	result(1, 3) = translation.y;
	result(2, 3) = translation.z;
	return result;
}

Mat4 scaleMatrix(Vec3 scale) {
	Mat4 result = identityMatrix();
	result(0, 0) = scale.x;
	result(1, 1) = scale.y;
	result(2, 2) = scale.z;
	return result;
}

Mat4 rotationX(float angle) {
	Mat4 result = identityMatrix();
	const float cosine = std::cos(angle);
	const float sine = std::sin(angle);
	result(1, 1) = cosine;
	result(1, 2) = -sine;
	result(2, 1) = sine;
	result(2, 2) = cosine;
	return result;
}

Mat4 rotationY(float angle) {
	Mat4 result = identityMatrix();
	const float cosine = std::cos(angle);
	const float sine = std::sin(angle);
	result(0, 0) = cosine;
	result(0, 2) = sine;
	result(2, 0) = -sine;
	result(2, 2) = cosine;
	return result;
}

Mat4 rotationZ(float angle) {
	Mat4 result = identityMatrix();
	const float cosine = std::cos(angle);
	const float sine = std::sin(angle);
	result(0, 0) = cosine;
	result(0, 1) = -sine;
	result(1, 0) = sine;
	result(1, 1) = cosine;
	return result;
}

Mat4 rotationEulerDegrees(Vec3 rotation_degrees) {
	const Mat4 rx = rotationX(rotation_degrees.x * degrees_to_radians);
	const Mat4 ry = rotationY(rotation_degrees.y * degrees_to_radians);
	const Mat4 rz = rotationZ(rotation_degrees.z * degrees_to_radians);
	return multiply(rz, multiply(ry, rx));
}

Mat4 lookAt(Vec3 eye, Vec3 target, Vec3 up) {
	const Vec3 forward = normalize(target - eye);
	const Vec3 side = normalize(cross(forward, up));
	const Vec3 camera_up = cross(side, forward);

	Mat4 result = identityMatrix();
	result(0, 0) = side.x;
	result(0, 1) = side.y;
	result(0, 2) = side.z;
	result(0, 3) = -dot(side, eye);

	result(1, 0) = camera_up.x;
	result(1, 1) = camera_up.y;
	result(1, 2) = camera_up.z;
	result(1, 3) = -dot(camera_up, eye);

	result(2, 0) = -forward.x;
	result(2, 1) = -forward.y;
	result(2, 2) = -forward.z;
	result(2, 3) = dot(forward, eye);
	return result;
}

Mat4 perspectiveMatrix(float fov_degrees, float aspect, float near_plane, float far_plane) {
	Mat4 result;
	const float focal_length = 1.0f / std::tan(fov_degrees * degrees_to_radians * 0.5f);

	result(0, 0) = focal_length / aspect;
	
	result(1, 1) = -focal_length;
	result(2, 2) = far_plane / (near_plane - far_plane);
	result(2, 3) = (far_plane * near_plane) / (near_plane - far_plane);
	result(3, 2) = -1.0f;
	return result;
}

Mat4 orthographicMatrix(float view_height, float aspect,
						float near_plane, float far_plane) {
	Mat4 result = identityMatrix();
	const float half_height = view_height * 0.5f;
	const float half_width = half_height * aspect;
	const float depth = far_plane - near_plane;

	result(0, 0) = 1.0f / half_width;
	result(1, 1) = -1.0f / half_height;
	result(2, 2) = -1.0f / depth;
	result(2, 3) = -near_plane / depth;
	return result;
}

float wrap01(float value) {
	value -= std::floor(value);
	return value;
}

Vec3 hsvToRgb(float hue, float saturation, float value) {
	hue = wrap01(hue) * 6.0f;
	const int sector = static_cast<int>(std::floor(hue));
	const float fraction = hue - static_cast<float>(sector);
	const float p = value * (1.0f - saturation);
	const float q = value * (1.0f - saturation * fraction);
	const float t = value * (1.0f - saturation * (1.0f - fraction));

	switch (sector % 6) {
	case 0: return {value, t, p};
	case 1: return {q, value, p};
	case 2: return {p, value, t};
	case 3: return {p, q, value};
	case 4: return {t, p, value};
	default: return {value, p, q};
	}
}

Vec3 proceduralVertexColor(Vec3 position) {
	const float angle = std::atan2(position.z, position.x);
	const float angle01 = angle / tau + 0.5f;
	const float height01 = std::clamp(
		(position.y + cone_half_height) / cone_height, 0.0f, 1.0f);
	const float radial01 = std::clamp(
		std::sqrt(position.x * position.x + position.z * position.z) / cone_radius,
		0.0f, 1.0f);

	const float hue = 0.03f + 0.82f * angle01 + 0.08f * height01
	                  + 0.04f * radial01;
	return hsvToRgb(hue, 0.72f, 0.55f + 0.40f * height01);
}

void addVertex(std::vector<Vertex>& vertices, Vec3 position, Vec3 normal) {
	const Vec3 color = proceduralVertexColor(position);
	vertices.push_back({
		{position.x, position.y, position.z},
		{normal.x, normal.y, normal.z},
		{color.x, color.y, color.z},
	});
}

void addTriangle(std::vector<Vertex>& vertices,
				    Vec3 p0, Vec3 n0,
				    Vec3 p1, Vec3 n1,
				    Vec3 p2, Vec3 n2) {
	addVertex(vertices, p0, n0);
	addVertex(vertices, p1, n1);
	addVertex(vertices, p2, n2);
}

std::vector<Vertex> buildConeMesh() {
	std::vector<Vertex> vertices;
	vertices.reserve(cone_segment_count * 9);

	const Vec3 apex = {0.0f, cone_half_height, 0.0f};
	const Vec3 bottom_center = {0.0f, -cone_half_height, 0.0f};

	for (uint32_t segment = 0; segment < cone_segment_count; ++segment) {
		const float angle0 = tau * static_cast<float>(segment)
		                        / static_cast<float>(cone_segment_count);
		const float angle1 = tau * static_cast<float>(segment + 1)
		                        / static_cast<float>(cone_segment_count);
		const float middle_angle = (angle0 + angle1) * 0.5f;

		const Vec3 base0 = {
			cone_radius * std::cos(angle0),
			-cone_half_height,
			cone_radius * std::sin(angle0),
		};
		const Vec3 base1 = {
			cone_radius * std::cos(angle1),
			-cone_half_height,
			cone_radius * std::sin(angle1),
		};

		const Vec3 normal0 = normalize({
			cone_height * std::cos(angle0),
			cone_radius,
			cone_height * std::sin(angle0),
		});
		const Vec3 normal1 = normalize({
			cone_height * std::cos(angle1),
			cone_radius,
			cone_height * std::sin(angle1),
		});
		const Vec3 apex_normal = normalize({
			cone_height * std::cos(middle_angle),
			cone_radius,
			cone_height * std::sin(middle_angle),
		});

		addTriangle(vertices, apex, apex_normal, base0, normal0, base1, normal1);

		const Vec3 cap_normal = {0.0f, -1.0f, 0.0f};
		addTriangle(vertices, bottom_center, cap_normal, base1, cap_normal,
					base0, cap_normal);
	}

	return vertices;
}

bool createConeVertexBuffer() {
	const std::vector<Vertex> vertices = buildConeMesh();
	const VkDeviceSize buffer_size =
		static_cast<VkDeviceSize>(vertices.size() * sizeof(Vertex));

	VkBufferCreateInfo buffer_info{};
	buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	buffer_info.size = buffer_size;
	buffer_info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
	buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo allocation_info{};
	allocation_info.usage = VMA_MEMORY_USAGE_AUTO;
	allocation_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
	                        | VMA_ALLOCATION_CREATE_MAPPED_BIT;

	VmaAllocationInfo actual_allocation_info{};
	if (vmaCreateBuffer(graphics::internal::context.allocator, &buffer_info,
						&allocation_info, &cone_vertex_buffer,
						&cone_vertex_allocation, &actual_allocation_info)
		!= VK_SUCCESS) {
		std::cerr << "Failed to create cone vertex buffer\n";
		return false;
	}

	std::memcpy(actual_allocation_info.pMappedData, vertices.data(), buffer_size);
	if (vmaFlushAllocation(graphics::internal::context.allocator,
						    cone_vertex_allocation, 0, buffer_size)
		!= VK_SUCCESS) {
		std::cerr << "Failed to flush cone vertex buffer\n";
		vmaDestroyBuffer(graphics::internal::context.allocator,
						    cone_vertex_buffer, cone_vertex_allocation);
		cone_vertex_buffer = VK_NULL_HANDLE;
		cone_vertex_allocation = VK_NULL_HANDLE;
		return false;
	}

	cone_vertex_count = static_cast<uint32_t>(vertices.size());
	return true;
}

std::vector<char> readShaderFile(const std::string& file_name) {
	std::vector<std::string> candidates = {
		"shaders/" + file_name,
		"../shaders/" + file_name,
	};
#ifdef VULKAN_LAB_SHADER_DIR
	candidates.emplace_back(std::string(VULKAN_LAB_SHADER_DIR) + "/" + file_name);
#endif

	for (const std::string& path : candidates) {
		std::ifstream file(path, std::ios::ate | std::ios::binary);
		if (!file.is_open()) {
			continue;
		}

		const std::streamsize file_size = file.tellg();
		if (file_size <= 0 || file_size % 4 != 0) {
			std::cerr << "Invalid SPIR-V shader file: " << path << '\n';
			return {};
		}

		std::vector<char> code(static_cast<size_t>(file_size));
		file.seekg(0);
		file.read(code.data(), file_size);
		if (!file) {
			std::cerr << "Failed to read shader file: " << path << '\n';
			return {};
		}
		return code;
	}

	std::cerr << "Failed to open shader file: " << file_name << "\nSearched paths:\n";
	for (const std::string& path : candidates) {
		std::cerr << "  " << path << '\n';
	}
	return {};
}

VkShaderModule createShaderModule(const std::vector<char>& code) {
	VkShaderModuleCreateInfo create_info{};
	create_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	create_info.codeSize = code.size();
	create_info.pCode = reinterpret_cast<const uint32_t*>(code.data());

	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(graphics::internal::context.device, &create_info,
							    nullptr, &module) != VK_SUCCESS) {
		return VK_NULL_HANDLE;
	}
	return module;
}

bool createConePipeline() {
	auto& context = graphics::internal::context;

	const std::vector<char> vertex_code = readShaderFile("cone.vert.spv");
	const std::vector<char> fragment_code = readShaderFile("cone.frag.spv");
	if (vertex_code.empty() || fragment_code.empty()) {
		return false;
	}

	const VkShaderModule vertex_module = createShaderModule(vertex_code);
	const VkShaderModule fragment_module = createShaderModule(fragment_code);
	if (vertex_module == VK_NULL_HANDLE || fragment_module == VK_NULL_HANDLE) {
		std::cerr << "Failed to create cone shader modules\n";
		if (vertex_module != VK_NULL_HANDLE) {
			vkDestroyShaderModule(context.device, vertex_module, nullptr);
		}
		if (fragment_module != VK_NULL_HANDLE) {
			vkDestroyShaderModule(context.device, fragment_module, nullptr);
		}
		return false;
	}

	VkPushConstantRange push_constant_range{};
	push_constant_range.stageFlags =
		VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
	push_constant_range.offset = 0;
	push_constant_range.size = sizeof(PushConstants);

	VkPipelineLayoutCreateInfo layout_info{};
	layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	layout_info.pushConstantRangeCount = 1;
	layout_info.pPushConstantRanges = &push_constant_range;

	VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr,
							    &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create cone pipeline layout\n";
		vkDestroyShaderModule(context.device, vertex_module, nullptr);
		vkDestroyShaderModule(context.device, fragment_module, nullptr);
		return false;
	}

	const VkPipelineShaderStageCreateInfo shader_stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertex_module,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragment_module,
			.pName = "main",
		},
	};

	const VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription vertex_attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, normal),
		},
		{
			.location = 2,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, color),
		},
	};

	VkPipelineVertexInputStateCreateInfo vertex_input{};
	vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vertex_input.vertexBindingDescriptionCount = 1;
	vertex_input.pVertexBindingDescriptions = &vertex_binding;
	vertex_input.vertexAttributeDescriptionCount =
		static_cast<uint32_t>(std::size(vertex_attributes));
	vertex_input.pVertexAttributeDescriptions = vertex_attributes;

	VkPipelineInputAssemblyStateCreateInfo input_assembly{};
	input_assembly.sType =
		VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	input_assembly.primitiveRestartEnable = VK_FALSE;

	VkPipelineViewportStateCreateInfo viewport_state{};
	viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	viewport_state.viewportCount = 1;
	viewport_state.scissorCount = 1;

	VkPipelineRasterizationStateCreateInfo rasterization{};
	rasterization.sType =
		VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	rasterization.depthClampEnable = VK_FALSE;
	rasterization.rasterizerDiscardEnable = VK_FALSE;
	rasterization.polygonMode = VK_POLYGON_MODE_FILL;
	rasterization.cullMode = VK_CULL_MODE_NONE;
	rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rasterization.depthBiasEnable = VK_FALSE;
	rasterization.lineWidth = 1.0f;

	VkPipelineMultisampleStateCreateInfo multisampling{};
	multisampling.sType =
		VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	multisampling.sampleShadingEnable = VK_FALSE;

	VkPipelineDepthStencilStateCreateInfo depth_stencil{};
	depth_stencil.sType =
		VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	depth_stencil.depthTestEnable = VK_TRUE;
	depth_stencil.depthWriteEnable = VK_TRUE;
	depth_stencil.depthCompareOp = VK_COMPARE_OP_LESS;
	depth_stencil.depthBoundsTestEnable = VK_FALSE;
	depth_stencil.stencilTestEnable = VK_FALSE;

	VkPipelineColorBlendAttachmentState color_attachment{};
	color_attachment.blendEnable = VK_FALSE;
	color_attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT
	                                | VK_COLOR_COMPONENT_G_BIT
	                                | VK_COLOR_COMPONENT_B_BIT
	                                | VK_COLOR_COMPONENT_A_BIT;

	VkPipelineColorBlendStateCreateInfo color_blending{};
	color_blending.sType =
		VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
	color_blending.logicOpEnable = VK_FALSE;
	color_blending.attachmentCount = 1;
	color_blending.pAttachments = &color_attachment;

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};
	VkPipelineDynamicStateCreateInfo dynamic_state{};
	dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dynamic_state.dynamicStateCount = static_cast<uint32_t>(std::size(dynamic_states));
	dynamic_state.pDynamicStates = dynamic_states;

	VkGraphicsPipelineCreateInfo pipeline_info{};
	pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	pipeline_info.stageCount = static_cast<uint32_t>(std::size(shader_stages));
	pipeline_info.pStages = shader_stages;
	pipeline_info.pVertexInputState = &vertex_input;
	pipeline_info.pInputAssemblyState = &input_assembly;
	pipeline_info.pViewportState = &viewport_state;
	pipeline_info.pRasterizationState = &rasterization;
	pipeline_info.pMultisampleState = &multisampling;
	pipeline_info.pDepthStencilState = &depth_stencil;
	pipeline_info.pColorBlendState = &color_blending;
	pipeline_info.pDynamicState = &dynamic_state;
	pipeline_info.layout = pipeline_layout;
	pipeline_info.renderPass = context.render_pass;
	pipeline_info.subpass = 0;

	VkPipeline pipeline = VK_NULL_HANDLE;
	const VkResult result = vkCreateGraphicsPipelines(
		context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline);

	vkDestroyShaderModule(context.device, vertex_module, nullptr);
	vkDestroyShaderModule(context.device, fragment_module, nullptr);

	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create cone graphics pipeline\n";
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		return false;
	}

	cone_pipeline_layout = pipeline_layout;
	cone_pipeline = pipeline;
	return true;
}

AnimationPose currentAnimationPose() {
	const float phase = static_cast<float>(settings.animation_time)
	                  + settings.path_phase_degrees * degrees_to_radians;

	AnimationPose pose{};
	pose.offset = {
		settings.orbit_radius * std::cos(phase),
		settings.vertical_amplitude
			* std::sin(settings.vertical_frequency * phase),
		settings.orbit_radius * std::sin(phase),
	};

	const float spin = static_cast<float>(settings.animation_time)
	                 * settings.spin_speed_degrees;
	const float swing = settings.rotation_amplitude_degrees;
	pose.rotation_degrees = {
		swing * std::sin(1.6f * phase),
		spin + 0.35f * swing * std::cos(2.0f * phase),
		0.7f * swing * std::sin(1.2f * phase + 0.8f),
	};
	return pose;
}

void copyMatrix(const Mat4& source, std::array<float, 16>& destination) {
	destination = source.values;
}

void drawCone(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

	const AnimationPose animation = currentAnimationPose();
	const Vec3 base_position = {
		settings.position[0],
		settings.position[1],
		settings.position[2],
	};
	const Vec3 base_rotation = {
		settings.rotation_degrees[0],
		settings.rotation_degrees[1],
		settings.rotation_degrees[2],
	};
	const Vec3 total_rotation = base_rotation + animation.rotation_degrees;
	const Vec3 model_scale = {
		settings.scale[0],
		settings.scale[1],
		settings.scale[2],
	};

	const Mat4 model_rotation = rotationEulerDegrees(total_rotation);
	const Mat4 model = multiply(
		translationMatrix(base_position + animation.offset),
		multiply(model_rotation, scaleMatrix(model_scale)));

	const Mat4 view = lookAt(
		{0.0f, 1.4f, 7.0f},
		{0.0f, 0.0f, 0.0f},
		{0.0f, 1.0f, 0.0f});

	const float aspect = static_cast<float>(context.swapchain_extent.width)
	                    / static_cast<float>(context.swapchain_extent.height);
	const float near_plane = std::max(settings.near_plane, 0.001f);
	const float far_plane = std::max(settings.far_plane, near_plane + 0.01f);
	const Mat4 projection =
		settings.projection == ProjectionMode::Perspective
			? perspectiveMatrix(settings.perspective_fov_degrees, aspect,
								near_plane, far_plane)
			: orthographicMatrix(settings.orthographic_height, aspect,
								near_plane, far_plane);

	PushConstants push_constants;
	copyMatrix(multiply(projection, multiply(view, model)), push_constants.mvp);

	const Mat4 normal_matrix = multiply(
		model_rotation,
		scaleMatrix({
			1.0f / model_scale.x,
			1.0f / model_scale.y,
			1.0f / model_scale.z,
		}));

	for (size_t column = 0; column < 3; ++column) {
		push_constants.normal.column[column][0] =
			normal_matrix(0, static_cast<int>(column));
		push_constants.normal.column[column][1] =
			normal_matrix(1, static_cast<int>(column));
		push_constants.normal.column[column][2] =
			normal_matrix(2, static_cast<int>(column));
	}
	push_constants.tint = {
		settings.model_tint[0],
		settings.model_tint[1],
		settings.model_tint[2],
		1.0f,
	};

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = static_cast<float>(context.swapchain_extent.width),
		.height = static_cast<float>(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor = {
		.offset = {0, 0},
		.extent = context.swapchain_extent,
	};

	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, cone_pipeline);

	const VkDeviceSize vertex_buffer_offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1,
						   &cone_vertex_buffer, &vertex_buffer_offset);
	vkCmdPushConstants(fd.command_buffer, cone_pipeline_layout,
					   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
					   0, sizeof(push_constants), &push_constants);
	vkCmdDraw(fd.command_buffer, cone_vertex_count, 1, 0, 0);
}

void drawInterface() {
	ImGui::SetNextWindowPos(ImVec2(16.0f, 16.0f), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(390.0f, 660.0f), ImGuiCond_FirstUseEver);

	ImGui::Begin("Cone laboratory - variant 9");
	ImGui::TextUnformatted("Procedurally generated cone");
	ImGui::TextDisabled("%.1f FPS", ImGui::GetIO().Framerate);
	ImGui::Separator();

	int projection_mode = static_cast<int>(settings.projection);
	if (ImGui::Combo("Projection", &projection_mode,
					 "Perspective\0Orthographic\0")) {
		settings.projection = static_cast<ProjectionMode>(projection_mode);
	}

	if (settings.projection == ProjectionMode::Perspective) {
		ImGui::SliderFloat("Vertical FOV", &settings.perspective_fov_degrees,
						   20.0f, 100.0f, "%.1f deg");
	} else {
		ImGui::SliderFloat("Orthographic height", &settings.orthographic_height,
						   2.0f, 18.0f, "%.2f units");
	}
	ImGui::DragFloat("Near plane", &settings.near_plane,
					 0.01f, 0.01f, 10.0f, "%.2f");
	ImGui::DragFloat("Far plane", &settings.far_plane,
					 0.5f, 10.0f, 200.0f, "%.1f");

	ImGui::SeparatorText("Base transform");
	ImGui::DragFloat3("Position", settings.position, 0.01f,
					  -10.0f, 10.0f, "%.2f");
	ImGui::DragFloat3("Rotation", settings.rotation_degrees, 0.5f,
					  -180.0f, 180.0f, "%.1f deg");
	ImGui::DragFloat3("Scale", settings.scale, 0.01f,
					  0.05f, 5.0f, "%.2f");

	if (ImGui::Button("Reset transform")) {
		const float position[] = {0.0f, 0.0f, 0.0f};
		const float rotation[] = {0.0f, 0.0f, 0.0f};
		const float scale[] = {1.0f, 1.0f, 1.0f};
		std::copy(std::begin(position), std::end(position), settings.position);
		std::copy(std::begin(rotation), std::end(rotation), settings.rotation_degrees);
		std::copy(std::begin(scale), std::end(scale), settings.scale);
	}

	ImGui::SeparatorText("Vertex-color multiplier");
	ImGui::ColorEdit3("Model color", settings.model_tint);
	ImGui::SameLine();
	if (ImGui::Button("Reset color")) {
		settings.model_tint[0] = 1.0f;
		settings.model_tint[1] = 1.0f;
		settings.model_tint[2] = 1.0f;
	}

	ImGui::SeparatorText("Complex trajectory");
	bool playing = settings.animation_playing;
	if (ImGui::Checkbox("Playing", &playing)) {
		settings.animation_playing = playing;
	}
	ImGui::SameLine();
	if (ImGui::Button("Restart path")) {
		settings.animation_time = 0.0;
	}

	ImGui::SliderFloat("Animation speed", &settings.animation_speed,
					   -2.0f, 4.0f, "%.2fx");
	ImGui::SliderFloat("Orbit radius", &settings.orbit_radius,
					   0.0f, 6.0f, "%.2f");
	ImGui::SliderFloat("Vertical amplitude", &settings.vertical_amplitude,
					   0.0f, 4.0f, "%.2f");
	ImGui::SliderFloat("Vertical frequency", &settings.vertical_frequency,
					   0.25f, 5.0f, "%.2f");
	ImGui::SliderFloat("Rotation amplitude",
					   &settings.rotation_amplitude_degrees,
					   0.0f, 180.0f, "%.1f deg");
	ImGui::SliderFloat("Spin speed", &settings.spin_speed_degrees,
					   -180.0f, 180.0f, "%.1f deg/s");
	ImGui::SliderFloat("Path phase", &settings.path_phase_degrees,
					   0.0f, 360.0f, "%.1f deg");

	if (ImGui::Button("Reset all controls")) {
		settings = LabSettings{};
	}

	ImGui::Separator();
	ImGui::TextWrapped(
		"Vertex colors are generated from each vertex's local position. "
		"The model color above is multiplied by those colors in the fragment shader.");
	ImGui::End();
}

} // namespace

bool initialize() {
	settings = LabSettings{};
	update_clock_initialized = false;

	if (!createConeVertexBuffer()) {
		return false;
	}
	if (!createConePipeline()) {
		vmaDestroyBuffer(graphics::internal::context.allocator, cone_vertex_buffer, cone_vertex_allocation);
		cone_vertex_buffer = VK_NULL_HANDLE;
		cone_vertex_allocation = VK_NULL_HANDLE;
		return false;
	}

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	if (cone_pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, cone_pipeline, nullptr);
		cone_pipeline = VK_NULL_HANDLE;
	}
	if (cone_pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, cone_pipeline_layout, nullptr);
		cone_pipeline_layout = VK_NULL_HANDLE;
	}
	if (cone_vertex_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, cone_vertex_buffer, cone_vertex_allocation);
		cone_vertex_buffer = VK_NULL_HANDLE;
		cone_vertex_allocation = VK_NULL_HANDLE;
	}
}

void update(double time) {
	if (update_clock_initialized) {
		const double frame_delta =
			std::clamp(time - previous_update_time, 0.0, 0.1);
		if (settings.animation_playing) {
			settings.animation_time +=
				frame_delta * static_cast<double>(settings.animation_speed);
		}
	} else {
		update_clock_initialized = true;
	}
	previous_update_time = time;

	drawInterface();
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

	VkCommandBufferBeginInfo begin_info{};
	begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

	vkResetCommandBuffer(fd.command_buffer, 0);
	vkBeginCommandBuffer(fd.command_buffer, &begin_info);

	VkClearValue clear_values[2]{};
	clear_values[0].color = {{0.1f, 0.1f, 0.15f, 1.0f}}; 
	clear_values[1].depthStencil = {1.0f, 0};            

	VkRenderPassBeginInfo rp_begin_info{};
	rp_begin_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
	rp_begin_info.renderPass = context.render_pass;
	rp_begin_info.framebuffer = fd.framebuffer;
	rp_begin_info.renderArea.offset = {0, 0};
	rp_begin_info.renderArea.extent = context.swapchain_extent;
	rp_begin_info.clearValueCount = 2;
	rp_begin_info.pClearValues = clear_values;

	vkCmdBeginRenderPass(fd.command_buffer, &rp_begin_info, VK_SUBPASS_CONTENTS_INLINE);

	drawCone(fd);

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
