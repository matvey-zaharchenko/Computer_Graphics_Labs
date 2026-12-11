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

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace application {

namespace {

constexpr uint32_t cone_segment_count = 48;
constexpr float cone_radius = 1.0f;
constexpr float cone_height = 2.0f;
constexpr float cone_half_height = cone_height * 0.5f;
constexpr float pi = 3.14159265358979323846f;
constexpr float degrees_to_radians = pi / 180.0f;
constexpr float tau = 2.0f * pi;
constexpr uint32_t max_light_capacity = 32;
constexpr uint32_t max_model_count = 8;
constexpr uint32_t shadow_map_resolution = 2048;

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
	float texcoord[2];
};

struct GpuSceneData {
	alignas(16) std::array<float, 16> view_projection{};
	alignas(16) std::array<float, 16> light_view_projection{};
	alignas(16) std::array<float, 4> camera_position{};
	alignas(16) std::array<float, 4> ambient_color_intensity{};
	alignas(16) std::array<float, 4> directional_direction{};
	alignas(16) std::array<float, 4> directional_color_intensity{};
	alignas(16) std::array<float, 4> shadow_parameters{};
	alignas(16) std::array<uint32_t, 4> light_counts{};
};

struct GpuModelData {
	alignas(16) std::array<float, 16> model{};
	alignas(16) std::array<float, 16> normal_matrix{};
	alignas(16) std::array<float, 4> albedo{};
	alignas(16) std::array<float, 4> specular_color{};
	alignas(16) std::array<float, 4> material_parameters{};
};

struct GpuPointLight {
	alignas(16) std::array<float, 4> position_intensity{};
	alignas(16) std::array<float, 4> color{};
};

struct GpuSpotLight {
	alignas(16) std::array<float, 4> position_intensity{};
	alignas(16) std::array<float, 4> direction_inner_cos{};
	alignas(16) std::array<float, 4> color_outer_cos{};
};

struct HostMappedBuffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	void* mapped = nullptr;
	VkDeviceSize size = 0;
};

struct TextureResource {
	std::string name;
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	VkDescriptorSet material_descriptor_set = VK_NULL_HANDLE;
};

struct TexturePushConstants {
	uint32_t nontrivial_sampling_enabled = 0;
	float time = 0.0f;
	float uv_scale = 2.0f;
	float blend_strength = 0.65f;
	alignas(16) std::array<float, 4> modulation{1.0f, 1.0f, 1.0f, 1.0f};
};

struct AnimationPose {
	Vec3 offset;
	Vec3 rotation_degrees;
};

static_assert(sizeof(Vertex) == sizeof(float) * 8);
static_assert(sizeof(GpuSceneData) == 224);
static_assert(sizeof(GpuModelData) == 176);
static_assert(sizeof(GpuPointLight) == 32);
static_assert(sizeof(GpuSpotLight) == 48);
static_assert(sizeof(TexturePushConstants) == 32);

LabSettings settings;

VkBuffer cone_vertex_buffer = VK_NULL_HANDLE;
VmaAllocation cone_vertex_allocation = VK_NULL_HANDLE;
VkBuffer cone_index_buffer = VK_NULL_HANDLE;
VmaAllocation cone_index_allocation = VK_NULL_HANDLE;
VkPipelineLayout cone_pipeline_layout = VK_NULL_HANDLE;
VkPipeline cone_pipeline = VK_NULL_HANDLE;
VkPipelineLayout shadow_pipeline_layout = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;
uint32_t cone_vertex_count = 0;
uint32_t cone_index_count = 0;
uint32_t floor_first_index = 0;
uint32_t floor_index_count = 0;

HostMappedBuffer scene_buffer;
HostMappedBuffer model_buffer;
HostMappedBuffer point_light_buffer;
HostMappedBuffer spot_light_buffer;

VkDescriptorSetLayout scene_descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout model_descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;
VkSampler texture_sampler = VK_NULL_HANDLE;
std::vector<VkDescriptorSet> model_descriptor_sets;
std::vector<TextureResource> textures;
VkDeviceSize model_stride = 0;
VkDeviceSize floor_model_offset = 0;

VkImage shadow_image = VK_NULL_HANDLE;
VmaAllocation shadow_image_allocation = VK_NULL_HANDLE;
VkImageView shadow_image_view = VK_NULL_HANDLE;
VkSampler shadow_sampler = VK_NULL_HANDLE;
VkImageLayout shadow_image_layout = VK_IMAGE_LAYOUT_UNDEFINED;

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

struct ConeMesh {
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
};

void addVertex(ConeMesh& mesh, Vec3 position, Vec3 normal,
			   float u, float v) {
	mesh.vertices.push_back({
		{position.x, position.y, position.z},
		{normal.x, normal.y, normal.z},
		{u, v},
	});
}

void addTriangle(ConeMesh& mesh,
				    Vec3 p0, Vec3 n0,
				    Vec3 p1, Vec3 n1,
				    Vec3 p2, Vec3 n2,
				    float u0, float v0,
				    float u1, float v1,
				    float u2, float v2) {
	const uint32_t first_index = static_cast<uint32_t>(mesh.vertices.size());
	addVertex(mesh, p0, n0, u0, v0);
	addVertex(mesh, p1, n1, u1, v1);
	addVertex(mesh, p2, n2, u2, v2);
	mesh.indices.push_back(first_index);
	mesh.indices.push_back(first_index + 1);
	mesh.indices.push_back(first_index + 2);
}

ConeMesh buildConeMesh() {
	ConeMesh mesh;
	mesh.vertices.reserve(cone_segment_count * 6);
	mesh.indices.reserve(cone_segment_count * 6);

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

		const float u0 = static_cast<float>(segment)
		               / static_cast<float>(cone_segment_count);
		const float u1 = static_cast<float>(segment + 1)
		               / static_cast<float>(cone_segment_count);
		const float um = (u0 + u1) * 0.5f;
		addTriangle(mesh, apex, apex_normal, base0, normal0, base1, normal1,
					um, 1.0f, u0, 0.0f, u1, 0.0f);

		const Vec3 cap_normal = {0.0f, -1.0f, 0.0f};
		addTriangle(mesh, bottom_center, cap_normal, base1, cap_normal,
					base0, cap_normal,
					0.5f, 0.5f,
					base1.x * 0.5f + 0.5f, base1.z * 0.5f + 0.5f,
					base0.x * 0.5f + 0.5f, base0.z * 0.5f + 0.5f);
	}

	return mesh;
}

void appendFloorMesh(ConeMesh& mesh, uint32_t& first_index,
					 uint32_t& index_count) {
	constexpr float floor_y = -2.0f;
	constexpr float half_size = 4.0f;
	const Vec3 normal = {0.0f, 1.0f, 0.0f};
	const Vec3 p0 = {-half_size, floor_y, -half_size};
	const Vec3 p1 = { half_size, floor_y, -half_size};
	const Vec3 p2 = { half_size, floor_y,  half_size};
	const Vec3 p3 = {-half_size, floor_y,  half_size};

	first_index = static_cast<uint32_t>(mesh.indices.size());
	addTriangle(mesh, p0, normal, p1, normal, p2, normal,
				0.0f, 0.0f, 3.0f, 0.0f, 3.0f, 3.0f);
	addTriangle(mesh, p0, normal, p2, normal, p3, normal,
				0.0f, 0.0f, 3.0f, 3.0f, 0.0f, 3.0f);
	index_count = 6;
}

bool createHostMappedBuffer(HostMappedBuffer& buffer, VkDeviceSize size,
							VkBufferUsageFlags usage, const char* name);
bool writeHostMappedBuffer(HostMappedBuffer& buffer, const void* data,
						   VkDeviceSize size);
void destroyHostMappedBuffer(HostMappedBuffer& buffer);

bool createConeVertexBuffer() {
	auto& context = graphics::internal::context;
	ConeMesh mesh = buildConeMesh();
	const uint32_t local_cone_index_count =
		static_cast<uint32_t>(mesh.indices.size());
	appendFloorMesh(mesh, floor_first_index, floor_index_count);
	const VkDeviceSize vertex_size =
		static_cast<VkDeviceSize>(mesh.vertices.size() * sizeof(Vertex));
	const VkDeviceSize index_size =
		static_cast<VkDeviceSize>(mesh.indices.size() * sizeof(uint32_t));

	HostMappedBuffer vertex_staging;
	HostMappedBuffer index_staging;
	if (!createHostMappedBuffer(vertex_staging, vertex_size,
								VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
								"cone vertex staging")
		|| !createHostMappedBuffer(index_staging, index_size,
								   VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
								   "cone index staging")) {
		destroyHostMappedBuffer(vertex_staging);
		destroyHostMappedBuffer(index_staging);
		return false;
	}
	if (!writeHostMappedBuffer(vertex_staging, mesh.vertices.data(), vertex_size)
		|| !writeHostMappedBuffer(index_staging, mesh.indices.data(), index_size)) {
		destroyHostMappedBuffer(vertex_staging);
		destroyHostMappedBuffer(index_staging);
		return false;
	}

	const VkBufferCreateInfo vertex_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = vertex_size,
		.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
		       | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VkBufferCreateInfo index_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = index_size,
		.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT
		       | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	VmaAllocationCreateInfo allocation_info{};
	allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

	if (vmaCreateBuffer(context.allocator, &vertex_info, &allocation_info,
						&cone_vertex_buffer, &cone_vertex_allocation, nullptr)
			!= VK_SUCCESS
		|| vmaCreateBuffer(context.allocator, &index_info, &allocation_info,
						   &cone_index_buffer, &cone_index_allocation, nullptr)
			!= VK_SUCCESS) {
		std::cerr << "Failed to create device-local cone buffers\n";
		if (cone_index_buffer != VK_NULL_HANDLE) {
			vmaDestroyBuffer(context.allocator, cone_index_buffer,
							 cone_index_allocation);
			cone_index_buffer = VK_NULL_HANDLE;
			cone_index_allocation = VK_NULL_HANDLE;
		}
		if (cone_vertex_buffer != VK_NULL_HANDLE) {
			vmaDestroyBuffer(context.allocator, cone_vertex_buffer,
							 cone_vertex_allocation);
			cone_vertex_buffer = VK_NULL_HANDLE;
			cone_vertex_allocation = VK_NULL_HANDLE;
		}
		destroyHostMappedBuffer(vertex_staging);
		destroyHostMappedBuffer(index_staging);
		return false;
	}

	const VkCommandPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	VkCommandPool command_pool = VK_NULL_HANDLE;
	VkCommandBuffer command_buffer = VK_NULL_HANDLE;
	if (vkCreateCommandPool(context.device, &pool_info, nullptr, &command_pool)
		!= VK_SUCCESS) {
		std::cerr << "Failed to create geometry upload command pool\n";
		if (cone_index_buffer != VK_NULL_HANDLE) {
			vmaDestroyBuffer(context.allocator, cone_index_buffer,
							 cone_index_allocation);
			cone_index_buffer = VK_NULL_HANDLE;
			cone_index_allocation = VK_NULL_HANDLE;
		}
		if (cone_vertex_buffer != VK_NULL_HANDLE) {
			vmaDestroyBuffer(context.allocator, cone_vertex_buffer,
							 cone_vertex_allocation);
			cone_vertex_buffer = VK_NULL_HANDLE;
			cone_vertex_allocation = VK_NULL_HANDLE;
		}
		destroyHostMappedBuffer(vertex_staging);
		destroyHostMappedBuffer(index_staging);
		return false;
	}
	const VkCommandBufferAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = command_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	if (vkAllocateCommandBuffers(context.device, &allocate_info, &command_buffer)
		!= VK_SUCCESS) {
		vkDestroyCommandPool(context.device, command_pool, nullptr);
		if (cone_index_buffer != VK_NULL_HANDLE) {
			vmaDestroyBuffer(context.allocator, cone_index_buffer,
							 cone_index_allocation);
			cone_index_buffer = VK_NULL_HANDLE;
			cone_index_allocation = VK_NULL_HANDLE;
		}
		if (cone_vertex_buffer != VK_NULL_HANDLE) {
			vmaDestroyBuffer(context.allocator, cone_vertex_buffer,
							 cone_vertex_allocation);
			cone_vertex_buffer = VK_NULL_HANDLE;
			cone_vertex_allocation = VK_NULL_HANDLE;
		}
		destroyHostMappedBuffer(vertex_staging);
		destroyHostMappedBuffer(index_staging);
		return false;
	}

	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(command_buffer, &begin_info);
	const VkBufferCopy vertex_copy = {0, 0, vertex_size};
	const VkBufferCopy index_copy = {0, 0, index_size};
	vkCmdCopyBuffer(command_buffer, vertex_staging.buffer,
					cone_vertex_buffer, 1, &vertex_copy);
	vkCmdCopyBuffer(command_buffer, index_staging.buffer,
					cone_index_buffer, 1, &index_copy);
	vkEndCommandBuffer(command_buffer);

	const VkSubmitInfo submit_info = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &command_buffer,
	};
	vkQueueSubmit(context.graphics_queue, 1, &submit_info, VK_NULL_HANDLE);
	vkQueueWaitIdle(context.graphics_queue);
	vkDestroyCommandPool(context.device, command_pool, nullptr);
	destroyHostMappedBuffer(vertex_staging);
	destroyHostMappedBuffer(index_staging);

	cone_vertex_count = static_cast<uint32_t>(mesh.vertices.size());
	cone_index_count = local_cone_index_count;
	return true;
}

void destroyHostMappedBuffer(HostMappedBuffer& buffer) {
	if (buffer.buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(graphics::internal::context.allocator,
						 buffer.buffer, buffer.allocation);
	}
	buffer = HostMappedBuffer{};
}

bool createHostMappedBuffer(HostMappedBuffer& buffer, VkDeviceSize size,
							VkBufferUsageFlags usage, const char* name) {
	VkBufferCreateInfo buffer_info{};
	buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	buffer_info.size = size;
	buffer_info.usage = usage;
	buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo allocation_info{};
	allocation_info.usage = VMA_MEMORY_USAGE_AUTO;
	allocation_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
	                        | VMA_ALLOCATION_CREATE_MAPPED_BIT;

	VmaAllocationInfo actual_allocation_info{};
	if (vmaCreateBuffer(graphics::internal::context.allocator, &buffer_info,
						&allocation_info, &buffer.buffer, &buffer.allocation,
						&actual_allocation_info)
		!= VK_SUCCESS) {
		std::cerr << "Failed to create " << name << " buffer\n";
		return false;
	}

	buffer.mapped = actual_allocation_info.pMappedData;
	buffer.size = size;
	return true;
}

bool writeHostMappedBuffer(HostMappedBuffer& buffer, const void* data,
						   VkDeviceSize size) {
	if (buffer.mapped == nullptr || size > buffer.size) {
		std::cerr << "Attempted to write an invalid host-mapped buffer\n";
		return false;
	}

	std::memcpy(buffer.mapped, data, size);
	if (vmaFlushAllocation(graphics::internal::context.allocator,
						   buffer.allocation, 0, size)
		!= VK_SUCCESS) {
		std::cerr << "Failed to flush host-mapped buffer\n";
		return false;
	}
	return true;
}

bool writeHostMappedBufferAt(HostMappedBuffer& buffer, const void* data,
							 VkDeviceSize offset, VkDeviceSize size) {
	if (buffer.mapped == nullptr || offset + size > buffer.size) {
		std::cerr << "Attempted to write outside a host-mapped buffer\n";
		return false;
	}

	std::memcpy(static_cast<unsigned char*>(buffer.mapped) + offset, data, size);
	if (vmaFlushAllocation(graphics::internal::context.allocator,
						   buffer.allocation, offset, size)
		!= VK_SUCCESS) {
		std::cerr << "Failed to flush an offset host-mapped buffer\n";
		return false;
	}
	return true;
}

void destroyTextureResources() {
	auto& context = graphics::internal::context;
	if (descriptor_pool != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
		descriptor_pool = VK_NULL_HANDLE;
		scene_descriptor_set = VK_NULL_HANDLE;
		model_descriptor_sets.clear();
	}
	for (TextureResource& texture : textures) {
		if (texture.view != VK_NULL_HANDLE) {
			vkDestroyImageView(context.device, texture.view, nullptr);
		}
		if (texture.image != VK_NULL_HANDLE) {
			vmaDestroyImage(context.allocator, texture.image, texture.allocation);
		}
	}
	textures.clear();
	if (texture_sampler != VK_NULL_HANDLE) {
		vkDestroySampler(context.device, texture_sampler, nullptr);
		texture_sampler = VK_NULL_HANDLE;
	}
}

bool createTextureSampler() {
	auto& context = graphics::internal::context;
	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.mipLodBias = 0.0f,
		.anisotropyEnable = VK_FALSE,
		.maxAnisotropy = 1.0f,
		.compareEnable = VK_FALSE,
		.compareOp = VK_COMPARE_OP_ALWAYS,
		.minLod = 0.0f,
		.maxLod = 0.0f,
		.borderColor = VK_BORDER_COLOR_INT_TRANSPARENT_BLACK,
		.unnormalizedCoordinates = VK_FALSE,
	};
	if (vkCreateSampler(context.device, &sampler_info, nullptr, &texture_sampler)
		!= VK_SUCCESS) {
		std::cerr << "Failed to create texture sampler\n";
		return false;
	}
	return true;
}

bool loadTextureFromFile(const char* display_name, const char* file_name) {
	auto& context = graphics::internal::context;

	std::vector<std::string> candidates = {
		std::string("textures/") + file_name,
		std::string("assets/textures/") + file_name,
	};
#ifdef VULKAN_LAB_TEXTURE_DIR
	candidates.emplace_back(std::string(VULKAN_LAB_TEXTURE_DIR) + "/" + file_name);
#endif

	int width = 0;
	int height = 0;
	int channels = 0;
	stbi_uc* pixels = nullptr;
	for (const std::string& path : candidates) {
		pixels = stbi_load(path.c_str(), &width, &height, &channels, 4);
		if (pixels != nullptr) {
			break;
		}
	}
	if (pixels == nullptr || width <= 0 || height <= 0) {
		std::cerr << "Failed to load texture " << file_name << ": "
				  << stbi_failure_reason() << '\n';
		return false;
	}

	VkFormat format = VK_FORMAT_R8G8B8A8_SRGB;
	VkFormatProperties format_properties{};
	vkGetPhysicalDeviceFormatProperties(context.physical_device, format,
										&format_properties);
	if ((format_properties.optimalTilingFeatures
		 & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0) {
		format = VK_FORMAT_R8G8B8A8_UNORM;
	}

	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = format,
		.extent = {
			static_cast<uint32_t>(width),
			static_cast<uint32_t>(height),
			1,
		},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT
		       | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	VmaAllocationCreateInfo allocation_info{};
	allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

	TextureResource texture;
	texture.name = display_name;
	if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
					   &texture.image, &texture.allocation, nullptr)
		!= VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan image for texture " << display_name
				  << '\n';
		stbi_image_free(pixels);
		return false;
	}

	const VkDeviceSize pixel_bytes =
		static_cast<VkDeviceSize>(width) * static_cast<VkDeviceSize>(height) * 4;
	HostMappedBuffer staging;
	if (!createHostMappedBuffer(staging, pixel_bytes,
								VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
								"texture staging")
		|| !writeHostMappedBuffer(staging, pixels, pixel_bytes)) {
		stbi_image_free(pixels);
		vmaDestroyImage(context.allocator, texture.image, texture.allocation);
		destroyHostMappedBuffer(staging);
		return false;
	}
	stbi_image_free(pixels);

	const VkCommandPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	VkCommandPool command_pool = VK_NULL_HANDLE;
	VkCommandBuffer command_buffer = VK_NULL_HANDLE;
	if (vkCreateCommandPool(context.device, &pool_info, nullptr, &command_pool)
		!= VK_SUCCESS) {
		destroyHostMappedBuffer(staging);
		vmaDestroyImage(context.allocator, texture.image, texture.allocation);
		return false;
	}
	const VkCommandBufferAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = command_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	vkAllocateCommandBuffers(context.device, &allocate_info, &command_buffer);
	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(command_buffer, &begin_info);

	const VkImageMemoryBarrier to_transfer = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = 0,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = texture.image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};
	vkCmdPipelineBarrier(command_buffer,
						 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
						 VK_PIPELINE_STAGE_TRANSFER_BIT,
						 0, 0, nullptr, 0, nullptr, 1, &to_transfer);

	const VkBufferImageCopy copy_region = {
		.bufferOffset = 0,
		.bufferRowLength = 0,
		.bufferImageHeight = 0,
		.imageSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.mipLevel = 0,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
		.imageOffset = {0, 0, 0},
		.imageExtent = {
			static_cast<uint32_t>(width),
			static_cast<uint32_t>(height),
			1,
		},
	};
	vkCmdCopyBufferToImage(command_buffer, staging.buffer, texture.image,
						   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
						   1, &copy_region);

	const VkImageMemoryBarrier to_shader = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = texture.image,
		.subresourceRange = to_transfer.subresourceRange,
	};
	vkCmdPipelineBarrier(command_buffer,
						 VK_PIPELINE_STAGE_TRANSFER_BIT,
						 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
						 0, 0, nullptr, 0, nullptr, 1, &to_shader);
	vkEndCommandBuffer(command_buffer);

	const VkSubmitInfo submit_info = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &command_buffer,
	};
	vkQueueSubmit(context.graphics_queue, 1, &submit_info, VK_NULL_HANDLE);
	vkQueueWaitIdle(context.graphics_queue);
	vkDestroyCommandPool(context.device, command_pool, nullptr);
	destroyHostMappedBuffer(staging);

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = texture.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = format,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &texture.view)
		!= VK_SUCCESS) {
		vmaDestroyImage(context.allocator, texture.image, texture.allocation);
		return false;
	}

	textures.push_back(std::move(texture));
	return true;
}

bool loadAllTextures() {
	stbi_set_flip_vertically_on_load(1);
	if (!createTextureSampler()) {
		return false;
	}
	if (!loadTextureFromFile("Checker weave", "checker.png")
		|| !loadTextureFromFile("Sunset stripes", "stripes.png")
		|| !loadTextureFromFile("Radial glow", "radial.png")) {
		destroyTextureResources();
		return false;
	}
	return true;
}

bool createShadowResources() {
	auto& context = graphics::internal::context;
	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_D32_SFLOAT,
		.extent = {shadow_map_resolution, shadow_map_resolution, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
		       | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	VmaAllocationCreateInfo allocation_info{};
	allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
					   &shadow_image, &shadow_image_allocation, nullptr)
		!= VK_SUCCESS) {
		std::cerr << "Failed to create shadow map image\n";
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = shadow_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = VK_FORMAT_D32_SFLOAT,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};
	if (vkCreateImageView(context.device, &view_info, nullptr,
						  &shadow_image_view)
		!= VK_SUCCESS) {
		std::cerr << "Failed to create shadow map image view\n";
		vmaDestroyImage(context.allocator, shadow_image,
						shadow_image_allocation);
		shadow_image = VK_NULL_HANDLE;
		shadow_image_allocation = VK_NULL_HANDLE;
		return false;
	}

	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.mipLodBias = 0.0f,
		.anisotropyEnable = VK_FALSE,
		.maxAnisotropy = 1.0f,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.minLod = 0.0f,
		.maxLod = 0.0f,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
		.unnormalizedCoordinates = VK_FALSE,
	};
	if (vkCreateSampler(context.device, &sampler_info, nullptr,
						&shadow_sampler)
		!= VK_SUCCESS) {
		std::cerr << "Failed to create comparison sampler for shadows\n";
		vkDestroyImageView(context.device, shadow_image_view, nullptr);
		vmaDestroyImage(context.allocator, shadow_image,
						shadow_image_allocation);
		shadow_image_view = VK_NULL_HANDLE;
		shadow_image = VK_NULL_HANDLE;
		shadow_image_allocation = VK_NULL_HANDLE;
		return false;
	}
	return true;
}

void destroyShadowResources() {
	auto& context = graphics::internal::context;
	if (shadow_sampler != VK_NULL_HANDLE) {
		vkDestroySampler(context.device, shadow_sampler, nullptr);
		shadow_sampler = VK_NULL_HANDLE;
	}
	if (shadow_image_view != VK_NULL_HANDLE) {
		vkDestroyImageView(context.device, shadow_image_view, nullptr);
		shadow_image_view = VK_NULL_HANDLE;
	}
	if (shadow_image != VK_NULL_HANDLE) {
		vmaDestroyImage(context.allocator, shadow_image,
						shadow_image_allocation);
		shadow_image = VK_NULL_HANDLE;
		shadow_image_allocation = VK_NULL_HANDLE;
	}
	shadow_image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
}

void destroyDescriptorResources() {
	auto& context = graphics::internal::context;
	if (descriptor_pool != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
		descriptor_pool = VK_NULL_HANDLE;
		scene_descriptor_set = VK_NULL_HANDLE;
		model_descriptor_sets.clear();
	}
	if (scene_descriptor_set_layout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device,
									 scene_descriptor_set_layout, nullptr);
		scene_descriptor_set_layout = VK_NULL_HANDLE;
	}
	if (model_descriptor_set_layout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device,
									 model_descriptor_set_layout, nullptr);
		model_descriptor_set_layout = VK_NULL_HANDLE;
	}

	destroyHostMappedBuffer(scene_buffer);
	destroyHostMappedBuffer(model_buffer);
	destroyHostMappedBuffer(point_light_buffer);
	destroyHostMappedBuffer(spot_light_buffer);
}

bool createDescriptorResources() {
	auto& context = graphics::internal::context;
	if (textures.empty()) {
		std::cerr << "No textures loaded for material descriptor sets\n";
		return false;
	}

	VkPhysicalDeviceProperties device_properties{};
	vkGetPhysicalDeviceProperties(context.physical_device, &device_properties);
	const VkDeviceSize alignment = std::max<VkDeviceSize>(
		device_properties.limits.minUniformBufferOffsetAlignment, 1);
	model_stride = ((sizeof(GpuModelData) + alignment - 1) / alignment)
	             * alignment;
	floor_model_offset = model_stride;

	if (!createHostMappedBuffer(scene_buffer, sizeof(GpuSceneData),
								VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
								"scene uniform"))
		return false;
	if (!createHostMappedBuffer(model_buffer,
								model_stride * max_model_count,
								VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
								"dynamic model uniform array"))
		return false;
	if (!createHostMappedBuffer(
			point_light_buffer,
			sizeof(GpuPointLight) * max_light_capacity,
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			"point-light storage"))
		return false;
	if (!createHostMappedBuffer(
			spot_light_buffer,
			sizeof(GpuSpotLight) * max_light_capacity,
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			"spot-light storage"))
		return false;

	const VkDescriptorSetLayoutBinding scene_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};
	VkDescriptorSetLayoutCreateInfo scene_layout_info{};
	scene_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	scene_layout_info.bindingCount = static_cast<uint32_t>(std::size(scene_bindings));
	scene_layout_info.pBindings = scene_bindings;
	if (vkCreateDescriptorSetLayout(context.device, &scene_layout_info, nullptr,
									&scene_descriptor_set_layout)
		!= VK_SUCCESS) {
		std::cerr << "Failed to create scene descriptor set layout\n";
		destroyDescriptorResources();
		return false;
	}

	const VkDescriptorSetLayoutBinding model_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};
	VkDescriptorSetLayoutCreateInfo model_layout_info{};
	model_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	model_layout_info.bindingCount =
		static_cast<uint32_t>(std::size(model_bindings));
	model_layout_info.pBindings = model_bindings;
	if (vkCreateDescriptorSetLayout(context.device, &model_layout_info, nullptr,
									&model_descriptor_set_layout)
		!= VK_SUCCESS) {
		std::cerr << "Failed to create model descriptor set layout\n";
		destroyDescriptorResources();
		return false;
	}

	const uint32_t material_count = static_cast<uint32_t>(textures.size());
	const VkDescriptorPoolSize pool_sizes[] = {
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, material_count},
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
		{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, material_count * 2},
	};
	VkDescriptorPoolCreateInfo pool_info{};
	pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	pool_info.maxSets = 1 + material_count;
	pool_info.poolSizeCount = static_cast<uint32_t>(std::size(pool_sizes));
	pool_info.pPoolSizes = pool_sizes;
	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr,
							   &descriptor_pool)
		!= VK_SUCCESS) {
		std::cerr << "Failed to create descriptor pool\n";
		destroyDescriptorResources();
		return false;
	}

	std::vector<VkDescriptorSetLayout> set_layouts(
		1 + material_count, model_descriptor_set_layout);
	set_layouts[0] = scene_descriptor_set_layout;
	VkDescriptorSetAllocateInfo allocate_info{};
	allocate_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	allocate_info.descriptorPool = descriptor_pool;
	allocate_info.descriptorSetCount = 1 + material_count;
	allocate_info.pSetLayouts = set_layouts.data();
	std::vector<VkDescriptorSet> allocated_sets(1 + material_count,
												VK_NULL_HANDLE);
	if (vkAllocateDescriptorSets(context.device, &allocate_info,
								 allocated_sets.data())
		!= VK_SUCCESS) {
		std::cerr << "Failed to allocate scene and model descriptor sets\n";
		destroyDescriptorResources();
		return false;
	}
	scene_descriptor_set = allocated_sets[0];
	model_descriptor_sets.assign(allocated_sets.begin() + 1,
								 allocated_sets.end());
	for (size_t i = 0; i < textures.size(); ++i) {
		textures[i].material_descriptor_set = model_descriptor_sets[i];
	}

	const VkDescriptorBufferInfo scene_info = {
		.buffer = scene_buffer.buffer,
		.offset = 0,
		.range = sizeof(GpuSceneData),
	};
	const VkDescriptorBufferInfo model_info = {
		.buffer = model_buffer.buffer,
		.offset = 0,
		.range = sizeof(GpuModelData),
	};
	const VkDescriptorBufferInfo point_info = {
		.buffer = point_light_buffer.buffer,
		.offset = 0,
		.range = point_light_buffer.size,
	};
	const VkDescriptorBufferInfo spot_info = {
		.buffer = spot_light_buffer.buffer,
		.offset = 0,
		.range = spot_light_buffer.size,
	};

	VkWriteDescriptorSet writes[3]{};
	writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[0].dstSet = scene_descriptor_set;
	writes[0].dstBinding = 0;
	writes[0].descriptorCount = 1;
	writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	writes[0].pBufferInfo = &scene_info;

	writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[1].dstSet = scene_descriptor_set;
	writes[1].dstBinding = 1;
	writes[1].descriptorCount = 1;
	writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	writes[1].pBufferInfo = &point_info;

	writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[2].dstSet = scene_descriptor_set;
	writes[2].dstBinding = 2;
	writes[2].descriptorCount = 1;
	writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	writes[2].pBufferInfo = &spot_info;

	vkUpdateDescriptorSets(context.device,
						   static_cast<uint32_t>(std::size(writes)),
						   writes, 0, nullptr);

	for (TextureResource& texture : textures) {
		const VkDescriptorImageInfo image_info = {
			.sampler = texture_sampler,
			.imageView = texture.view,
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		};
		const VkDescriptorImageInfo shadow_info = {
			.sampler = shadow_sampler,
			.imageView = shadow_image_view,
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		};
		VkWriteDescriptorSet material_writes[3]{};
		material_writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		material_writes[0].dstSet = texture.material_descriptor_set;
		material_writes[0].dstBinding = 0;
		material_writes[0].descriptorCount = 1;
		material_writes[0].descriptorType =
			VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
		material_writes[0].pBufferInfo = &model_info;

		material_writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		material_writes[1].dstSet = texture.material_descriptor_set;
		material_writes[1].dstBinding = 1;
		material_writes[1].descriptorCount = 1;
		material_writes[1].descriptorType =
			VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		material_writes[1].pImageInfo = &image_info;

		material_writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		material_writes[2].dstSet = texture.material_descriptor_set;
		material_writes[2].dstBinding = 2;
		material_writes[2].descriptorCount = 1;
		material_writes[2].descriptorType =
			VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		material_writes[2].pImageInfo = &shadow_info;

		vkUpdateDescriptorSets(context.device,
							   static_cast<uint32_t>(std::size(material_writes)),
							   material_writes, 0, nullptr);
	}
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

	const VkDescriptorSetLayout descriptor_set_layouts[] = {
		scene_descriptor_set_layout,
		model_descriptor_set_layout,
	};
	const VkPushConstantRange texture_push_range = {
		.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		.offset = 0,
		.size = sizeof(TexturePushConstants),
	};

	VkPipelineLayoutCreateInfo layout_info{};
	layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	layout_info.setLayoutCount =
		static_cast<uint32_t>(std::size(descriptor_set_layouts));
	layout_info.pSetLayouts = descriptor_set_layouts;
	layout_info.pushConstantRangeCount = 1;
	layout_info.pPushConstantRanges = &texture_push_range;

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
			.format = VK_FORMAT_R32G32_SFLOAT,
			.offset = offsetof(Vertex, texcoord),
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

bool createShadowPipeline() {
	auto& context = graphics::internal::context;
	const std::vector<char> vertex_code = readShaderFile("shadow.vert.spv");
	if (vertex_code.empty()) {
		return false;
	}
	const VkShaderModule vertex_module = createShaderModule(vertex_code);
	if (vertex_module == VK_NULL_HANDLE) {
		std::cerr << "Failed to create shadow vertex shader module\n";
		return false;
	}

	const VkDescriptorSetLayout descriptor_set_layouts[] = {
		scene_descriptor_set_layout,
		model_descriptor_set_layout,
	};
	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = static_cast<uint32_t>(std::size(descriptor_set_layouts)),
		.pSetLayouts = descriptor_set_layouts,
	};
	VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr,
							   &pipeline_layout)
		!= VK_SUCCESS) {
		std::cerr << "Failed to create shadow pipeline layout\n";
		vkDestroyShaderModule(context.device, vertex_module, nullptr);
		return false;
	}

	const VkPipelineShaderStageCreateInfo shader_stage = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.module = vertex_module,
		.pName = "main",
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
			.format = VK_FORMAT_R32G32_SFLOAT,
			.offset = offsetof(Vertex, texcoord),
		},
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount =
			static_cast<uint32_t>(std::size(vertex_attributes)),
		.pVertexAttributeDescriptions = vertex_attributes,
	};
	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};
	const VkPipelineColorBlendStateCreateInfo color_blending = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
	};
	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};
	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = static_cast<uint32_t>(std::size(dynamic_states)),
		.pDynamicStates = dynamic_states,
	};
	const VkPipelineRenderingCreateInfo rendering_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.colorAttachmentCount = 0,
		.pColorAttachmentFormats = nullptr,
		.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
		.stencilAttachmentFormat = VK_FORMAT_UNDEFINED,
	};
	VkGraphicsPipelineCreateInfo pipeline_info{};
	pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	pipeline_info.pNext = &rendering_info;
	pipeline_info.stageCount = 1;
	pipeline_info.pStages = &shader_stage;
	pipeline_info.pVertexInputState = &vertex_input;
	pipeline_info.pInputAssemblyState = &input_assembly;
	pipeline_info.pViewportState = &viewport_state;
	pipeline_info.pRasterizationState = &rasterization;
	pipeline_info.pMultisampleState = &multisampling;
	pipeline_info.pDepthStencilState = &depth_stencil;
	pipeline_info.pColorBlendState = &color_blending;
	pipeline_info.pDynamicState = &dynamic_state;
	pipeline_info.layout = pipeline_layout;

	VkPipeline pipeline = VK_NULL_HANDLE;
	const VkResult result = vkCreateGraphicsPipelines(
		context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline);
	vkDestroyShaderModule(context.device, vertex_module, nullptr);
	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create dynamic-rendering shadow pipeline\n";
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		return false;
	}

	shadow_pipeline_layout = pipeline_layout;
	shadow_pipeline = pipeline;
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

Vec3 cameraForwardDirection() {
	const float yaw = settings.camera_yaw_degrees * degrees_to_radians;
	const float pitch =
		std::clamp(settings.camera_pitch_degrees, -89.0f, 89.0f)
		* degrees_to_radians;
	return normalize({
		std::cos(pitch) * std::cos(yaw),
		std::sin(pitch),
		std::cos(pitch) * std::sin(yaw),
	});
}

void updateSceneBuffer(const Mat4& view_projection,
					   const Mat4& light_view_projection) {
	GpuSceneData data;
	copyMatrix(view_projection, data.view_projection);
	copyMatrix(light_view_projection, data.light_view_projection);
	data.camera_position = {
		settings.camera_position[0],
		settings.camera_position[1],
		settings.camera_position[2],
		1.0f,
	};
	data.ambient_color_intensity = {
		settings.ambient_color[0],
		settings.ambient_color[1],
		settings.ambient_color[2],
		settings.ambient_intensity,
	};
	data.directional_direction = {
		settings.directional_direction[0],
		settings.directional_direction[1],
		settings.directional_direction[2],
		0.0f,
	};
	data.directional_color_intensity = {
		settings.directional_color[0],
		settings.directional_color[1],
		settings.directional_color[2],
		settings.directional_intensity,
	};
	data.shadow_parameters = {
		settings.shadows_enabled ? 1.0f : 0.0f,
		settings.shadow_depth_bias,
		settings.shadow_orthographic_size,
		0.0f,
	};
	data.light_counts = {
		std::min(static_cast<uint32_t>(settings.point_lights.size()),
				 max_light_capacity),
		std::min(static_cast<uint32_t>(settings.spot_lights.size()),
				 max_light_capacity),
		0,
		0,
	};

	if (!writeHostMappedBuffer(scene_buffer, &data, sizeof(data))) {
		std::cerr << "Failed to upload scene data\n";
	}
}

void updateModelBuffer(const Mat4& model, const Mat4& normal_matrix,
					   VkDeviceSize offset, const float* albedo,
					   const float* specular, float shininess) {
	GpuModelData data;
	copyMatrix(model, data.model);
	copyMatrix(normal_matrix, data.normal_matrix);
	data.albedo = {
		albedo[0],
		albedo[1],
		albedo[2],
		1.0f,
	};
	data.specular_color = {
		specular[0],
		specular[1],
		specular[2],
		1.0f,
	};
	data.material_parameters = {
		std::max(shininess, 1.0f),
		0.0f,
		0.0f,
		0.0f,
	};

	if (!writeHostMappedBufferAt(model_buffer, &data, offset, sizeof(data))) {
		std::cerr << "Failed to upload model data\n";
	}
}

void updateLightBuffers() {
	const uint32_t point_count =
		std::min(static_cast<uint32_t>(settings.point_lights.size()),
				 max_light_capacity);
	const uint32_t spot_count =
		std::min(static_cast<uint32_t>(settings.spot_lights.size()),
				 max_light_capacity);

	std::array<GpuPointLight, max_light_capacity> point_data{};
	for (uint32_t i = 0; i < point_count; ++i) {
		const PointLightSettings& source = settings.point_lights[i];
		point_data[i].position_intensity = {
			source.position[0],
			source.position[1],
			source.position[2],
			source.intensity,
		};
		point_data[i].color = {
			source.color[0],
			source.color[1],
			source.color[2],
			1.0f,
		};
	}

	std::array<GpuSpotLight, max_light_capacity> spot_data{};
	for (uint32_t i = 0; i < spot_count; ++i) {
		const SpotLightSettings& source = settings.spot_lights[i];
		const Vec3 direction = normalize({
			source.direction[0],
			source.direction[1],
			source.direction[2],
		});
		const float inner_degrees =
			std::clamp(source.inner_angle_degrees, 0.0f, 88.0f);
		float outer_degrees =
			std::clamp(source.outer_angle_degrees, 0.1f, 89.0f);
		if (outer_degrees <= inner_degrees) {
			outer_degrees = std::min(inner_degrees + 0.1f, 89.0f);
		}

		spot_data[i].position_intensity = {
			source.position[0],
			source.position[1],
			source.position[2],
			source.intensity,
		};
		spot_data[i].direction_inner_cos = {
			direction.x,
			direction.y,
			direction.z,
			std::cos(inner_degrees * degrees_to_radians),
		};
		spot_data[i].color_outer_cos = {
			source.color[0],
			source.color[1],
			source.color[2],
			std::cos(outer_degrees * degrees_to_radians),
		};
	}

	if (point_count > 0 &&
		!writeHostMappedBuffer(point_light_buffer, point_data.data(),
							   sizeof(GpuPointLight) * point_count)) {
		std::cerr << "Failed to upload point-light storage buffer\n";
	}
	if (spot_count > 0 &&
		!writeHostMappedBuffer(spot_light_buffer, spot_data.data(),
							   sizeof(GpuSpotLight) * spot_count)) {
		std::cerr << "Failed to upload spot-light storage buffer\n";
	}
}

Mat4 calculateLightViewProjection() {
	const Vec3 light_direction = normalize({
		settings.directional_direction[0],
		settings.directional_direction[1],
		settings.directional_direction[2],
	});
	const Vec3 target = {0.0f, 0.0f, 0.0f};
	const Vec3 light_position = target + light_direction * 12.0f;
	const Vec3 up = std::abs(light_direction.y) > 0.95f
		? Vec3{0.0f, 0.0f, 1.0f}
		: Vec3{0.0f, 1.0f, 0.0f};
	const Mat4 light_view = lookAt(light_position, target, up);
	const Mat4 light_projection = orthographicMatrix(
		std::max(settings.shadow_orthographic_size, 0.5f) * 2.0f,
		1.0f, 0.1f, 40.0f);
	return multiply(light_projection, light_view);
}

void transitionShadowImage(VkCommandBuffer command_buffer,
						   VkImageLayout new_layout) {
	if (shadow_image_layout == new_layout) {
		return;
	}

	const bool depth_layout =
		new_layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
	const VkPipelineStageFlags source_stage =
		shadow_image_layout == VK_IMAGE_LAYOUT_UNDEFINED
			? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
			: (shadow_image_layout ==
					   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
				   ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
				   : VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
					 | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT);
	const VkAccessFlags source_access =
		shadow_image_layout == VK_IMAGE_LAYOUT_UNDEFINED
			? 0
			: (shadow_image_layout ==
					   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
				   ? VK_ACCESS_SHADER_READ_BIT
				   : VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
	const VkPipelineStageFlags destination_stage = depth_layout
		? VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
			| VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
		: VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
	const VkAccessFlags destination_access = depth_layout
		? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
		: VK_ACCESS_SHADER_READ_BIT;

	const VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = source_access,
		.dstAccessMask = destination_access,
		.oldLayout = shadow_image_layout,
		.newLayout = new_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = shadow_image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};
	vkCmdPipelineBarrier(command_buffer, source_stage, destination_stage,
						 0, 0, nullptr, 0, nullptr, 1, &barrier);
	shadow_image_layout = new_layout;
}

void updateFrameBuffers() {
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

	const Vec3 camera_position = {
		settings.camera_position[0],
		settings.camera_position[1],
		settings.camera_position[2],
	};
	const Vec3 camera_forward = cameraForwardDirection();
	const Mat4 view = lookAt(
		camera_position,
		camera_position + camera_forward,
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

	const Mat4 normal_matrix = multiply(
		model_rotation,
		scaleMatrix({
			1.0f / model_scale.x,
			1.0f / model_scale.y,
			1.0f / model_scale.z,
		}));

	const Mat4 light_view_projection = calculateLightViewProjection();
	updateSceneBuffer(multiply(projection, view), light_view_projection);
	updateModelBuffer(model, normal_matrix, 0, settings.material_albedo,
					  settings.material_specular,
					  settings.material_shininess);

	const float floor_albedo[] = {0.50f, 0.55f, 0.62f};
	const float floor_specular[] = {0.12f, 0.12f, 0.12f};
	updateModelBuffer(identityMatrix(), identityMatrix(), floor_model_offset,
					  floor_albedo, floor_specular, 16.0f);
	updateLightBuffers();
}

void renderShadowMap(VkCommandBuffer command_buffer) {
	transitionShadowImage(command_buffer, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);

	const VkRenderingAttachmentInfo depth_attachment = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = shadow_image_view,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = {.depthStencil = {1.0f, 0}},
	};
	const VkRenderingInfo rendering_info = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = {
			.offset = {0, 0},
			.extent = {shadow_map_resolution, shadow_map_resolution},
		},
		.layerCount = 1,
		.colorAttachmentCount = 0,
		.pColorAttachments = nullptr,
		.pDepthAttachment = &depth_attachment,
	};
	vkCmdBeginRendering(command_buffer, &rendering_info);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = static_cast<float>(shadow_map_resolution),
		.height = static_cast<float>(shadow_map_resolution),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor = {
		.offset = {0, 0},
		.extent = {shadow_map_resolution, shadow_map_resolution},
	};
	vkCmdSetViewport(command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(command_buffer, 0, 1, &scissor);
	vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
					  shadow_pipeline);

	const size_t texture_index = static_cast<size_t>(std::clamp(
		settings.selected_texture, 0,
		static_cast<int>(textures.size()) - 1));
	const VkDescriptorSet descriptor_sets[] = {
		scene_descriptor_set,
		textures[texture_index].material_descriptor_set,
	};
	const uint32_t dynamic_offset = 0;
	vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
							shadow_pipeline_layout, 0,
							static_cast<uint32_t>(std::size(descriptor_sets)),
							descriptor_sets, 1, &dynamic_offset);
	const VkDeviceSize vertex_buffer_offset = 0;
	vkCmdBindVertexBuffers(command_buffer, 0, 1,
						   &cone_vertex_buffer, &vertex_buffer_offset);
	vkCmdBindIndexBuffer(command_buffer, cone_index_buffer, 0,
						 VK_INDEX_TYPE_UINT32);
	vkCmdDrawIndexed(command_buffer, cone_index_count, 1, 0, 0, 0);
	vkCmdEndRendering(command_buffer);

	transitionShadowImage(command_buffer,
						  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void drawCone(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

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

	const size_t selected_texture = static_cast<size_t>(std::clamp(
		settings.selected_texture, 0,
		static_cast<int>(textures.size()) - 1));
	const VkDescriptorSet descriptor_sets[] = {
		scene_descriptor_set,
		textures[selected_texture].material_descriptor_set,
	};
	const uint32_t dynamic_offset = 0;
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
							cone_pipeline_layout, 0,
							static_cast<uint32_t>(std::size(descriptor_sets)),
							descriptor_sets, 1, &dynamic_offset);

	TexturePushConstants texture_controls;
	texture_controls.nontrivial_sampling_enabled =
		settings.nontrivial_sampling_enabled ? 1u : 0u;
	texture_controls.time = static_cast<float>(settings.texture_time);
	texture_controls.uv_scale = settings.nontrivial_uv_scale;
	texture_controls.blend_strength = settings.nontrivial_blend;
	texture_controls.modulation = {
		settings.nontrivial_tint[0],
		settings.nontrivial_tint[1],
		settings.nontrivial_tint[2],
		1.0f,
	};
	vkCmdPushConstants(fd.command_buffer, cone_pipeline_layout,
					   VK_SHADER_STAGE_FRAGMENT_BIT, 0,
					   sizeof(texture_controls), &texture_controls);

	const VkDeviceSize vertex_buffer_offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1,
						   &cone_vertex_buffer, &vertex_buffer_offset);
	vkCmdBindIndexBuffer(fd.command_buffer, cone_index_buffer, 0,
						 VK_INDEX_TYPE_UINT32);
	vkCmdDrawIndexed(fd.command_buffer, cone_index_count, 1, 0, 0, 0);

	const size_t floor_texture = static_cast<size_t>(std::clamp(
		settings.selected_floor_texture, 0,
		static_cast<int>(textures.size()) - 1));
	const VkDescriptorSet floor_sets[] = {
		scene_descriptor_set,
		textures[floor_texture].material_descriptor_set,
	};
	const uint32_t floor_dynamic_offset =
		static_cast<uint32_t>(floor_model_offset);
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
							cone_pipeline_layout, 0,
							static_cast<uint32_t>(std::size(floor_sets)),
							floor_sets, 1, &floor_dynamic_offset);
	TexturePushConstants floor_texture_controls = texture_controls;
	floor_texture_controls.nontrivial_sampling_enabled = 0;
	vkCmdPushConstants(fd.command_buffer, cone_pipeline_layout,
					   VK_SHADER_STAGE_FRAGMENT_BIT, 0,
					   sizeof(floor_texture_controls),
					   &floor_texture_controls);
	vkCmdDrawIndexed(fd.command_buffer, floor_index_count, 1,
					 floor_first_index, 0, 0);
}

void drawInterface() {
	ImGui::SetNextWindowPos(ImVec2(16.0f, 16.0f), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(430.0f, 700.0f), ImGuiCond_FirstUseEver);

	ImGui::Begin("Cone laboratory - textures and shadows");
	ImGui::TextUnformatted("Variant 9: procedurally generated cone");
	ImGui::TextDisabled("%.1f FPS", ImGui::GetIO().Framerate);
	ImGui::Separator();

	if (ImGui::CollapsingHeader("Camera and projection",
								ImGuiTreeNodeFlags_DefaultOpen)) {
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
		ImGui::DragFloat3("Camera position", settings.camera_position,
						  0.02f, -20.0f, 20.0f, "%.2f");
		ImGui::SliderFloat("Camera yaw", &settings.camera_yaw_degrees,
						   -180.0f, 180.0f, "%.1f deg");
		ImGui::SliderFloat("Camera pitch", &settings.camera_pitch_degrees,
						   -89.0f, 89.0f, "%.1f deg");
		ImGui::DragFloat("Near plane", &settings.near_plane,
						 0.01f, 0.01f, 10.0f, "%.2f");
		ImGui::DragFloat("Far plane", &settings.far_plane,
						 0.5f, 10.0f, 200.0f, "%.1f");
		if (ImGui::Button("Look at origin")) {
			const Vec3 direction = normalize({
				-settings.camera_position[0],
				-settings.camera_position[1],
				-settings.camera_position[2],
			});
			settings.camera_yaw_degrees =
				std::atan2(direction.z, direction.x) / degrees_to_radians;
			settings.camera_pitch_degrees =
				std::asin(std::clamp(direction.y, -1.0f, 1.0f))
				/ degrees_to_radians;
		}
	}

	if (ImGui::CollapsingHeader("Directional and ambient light",
								ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Directional color", settings.directional_color);
		ImGui::SliderFloat("Directional intensity",
						   &settings.directional_intensity,
						   0.0f, 5.0f, "%.2f");
		ImGui::DragFloat3("Direction to directional light",
						  settings.directional_direction,
						  0.01f, -1.0f, 1.0f, "%.2f");
		ImGui::ColorEdit3("Ambient color", settings.ambient_color);
		ImGui::SliderFloat("Ambient intensity", &settings.ambient_intensity,
						   0.0f, 3.0f, "%.2f");
	}

	if (ImGui::CollapsingHeader("Blinn-Phong material",
								ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Albedo", settings.material_albedo);
		ImGui::ColorEdit3("Specular color", settings.material_specular);
		ImGui::SliderFloat("Shininess", &settings.material_shininess,
						   1.0f, 256.0f, "%.1f");
		ImGui::TextDisabled("Sampled texture is multiplied by material albedo.");
	}

	if (ImGui::CollapsingHeader("Albedo texture and sampling",
								ImGuiTreeNodeFlags_DefaultOpen)) {
		std::vector<const char*> texture_names;
		texture_names.reserve(textures.size());
		for (const TextureResource& texture : textures) {
			texture_names.push_back(texture.name.c_str());
		}
		if (!texture_names.empty()) {
			ImGui::Combo("Albedo texture", &settings.selected_texture,
						 texture_names.data(),
						 static_cast<int>(texture_names.size()));
		}
		ImGui::Checkbox("Nontrivial sampling",
						&settings.nontrivial_sampling_enabled);
		ImGui::SliderFloat("UV scale", &settings.nontrivial_uv_scale,
						   0.5f, 6.0f, "%.2f");
		ImGui::SliderFloat("Sampling blend", &settings.nontrivial_blend,
						   0.0f, 1.0f, "%.2f");
		ImGui::ColorEdit3("Sampling tint", settings.nontrivial_tint);
		ImGui::Text("Sampling time: %.2f", settings.texture_time);
		ImGui::SameLine();
		if (ImGui::Button("Reset sampling time")) {
			settings.texture_time = 0.0;
		}
	}

	if (ImGui::CollapsingHeader("Shadow map",
								ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Checkbox("Enable shadows", &settings.shadows_enabled);
		ImGui::SliderFloat("Shadow ortho half-size",
						   &settings.shadow_orthographic_size,
						   1.0f, 14.0f, "%.2f units");
		ImGui::SliderFloat("Depth bias", &settings.shadow_depth_bias,
						   0.0f, 0.01f, "%.5f");
		std::vector<const char*> floor_texture_names;
		floor_texture_names.reserve(textures.size());
		for (const TextureResource& texture : textures) {
			floor_texture_names.push_back(texture.name.c_str());
		}
		if (!floor_texture_names.empty()) {
			ImGui::Combo("Floor albedo texture",
						 &settings.selected_floor_texture,
						 floor_texture_names.data(),
						 static_cast<int>(floor_texture_names.size()));
		}
		ImGui::TextDisabled("Floor always uses ordinary single-sample texture lookup.");
		ImGui::TextDisabled("Shadow map: %ux%u, comparison: LESS",
							shadow_map_resolution, shadow_map_resolution);
	}

	if (ImGui::CollapsingHeader("Point lights (storage buffer)",
								ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::Button("Add point light") &&
			settings.point_lights.size() < max_light_capacity) {
			settings.point_lights.push_back(PointLightSettings{});
		}
		ImGui::SameLine();
		ImGui::Text("%zu / %u", settings.point_lights.size(), max_light_capacity);

		for (int i = 0; i < static_cast<int>(settings.point_lights.size()); ++i) {
			PointLightSettings& light = settings.point_lights[static_cast<size_t>(i)];
			ImGui::PushID(i);
			if (ImGui::CollapsingHeader("Point light")) {
				ImGui::DragFloat3("Position", light.position,
								  0.02f, -20.0f, 20.0f, "%.2f");
				ImGui::ColorEdit3("Color", light.color);
				ImGui::SliderFloat("Intensity", &light.intensity,
								   0.0f, 100.0f, "%.2f");
				if (ImGui::Button("Remove point light")) {
					ImGui::PopID();
					settings.point_lights.erase(
						settings.point_lights.begin() + i);
					--i;
					continue;
				}
			}
			ImGui::PopID();
		}
	}

	if (ImGui::CollapsingHeader("Spot lights (storage buffer)",
								ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::Button("Add spot light") &&
			settings.spot_lights.size() < max_light_capacity) {
			settings.spot_lights.push_back(SpotLightSettings{});
		}
		ImGui::SameLine();
		ImGui::Text("%zu / %u", settings.spot_lights.size(), max_light_capacity);

		for (int i = 0; i < static_cast<int>(settings.spot_lights.size()); ++i) {
			SpotLightSettings& light = settings.spot_lights[static_cast<size_t>(i)];
			ImGui::PushID(i);
			if (ImGui::CollapsingHeader("Spot light")) {
				ImGui::DragFloat3("Position", light.position,
								  0.02f, -20.0f, 20.0f, "%.2f");
				ImGui::DragFloat3("Direction", light.direction,
								  0.01f, -1.0f, 1.0f, "%.2f");
				ImGui::ColorEdit3("Color", light.color);
				ImGui::SliderFloat("Intensity", &light.intensity,
								   0.0f, 150.0f, "%.2f");
				ImGui::SliderFloat("Inner angle", &light.inner_angle_degrees,
								   0.0f, 88.0f, "%.1f deg");
				ImGui::SliderFloat("Outer angle", &light.outer_angle_degrees,
								   0.1f, 89.0f, "%.1f deg");
				if (light.outer_angle_degrees <= light.inner_angle_degrees) {
					light.outer_angle_degrees =
						std::min(light.inner_angle_degrees + 0.5f, 89.0f);
				}
				if (ImGui::Button("Remove spot light")) {
					ImGui::PopID();
					settings.spot_lights.erase(settings.spot_lights.begin() + i);
					--i;
					continue;
				}
			}
			ImGui::PopID();
		}
	}

	if (ImGui::CollapsingHeader("Model transform and animation")) {
		ImGui::DragFloat3("Position##model", settings.position, 0.01f,
						  -10.0f, 10.0f, "%.2f");
		ImGui::DragFloat3("Rotation##model", settings.rotation_degrees, 0.5f,
						  -180.0f, 180.0f, "%.1f deg");
		ImGui::DragFloat3("Scale##model", settings.scale, 0.01f,
						  0.05f, 5.0f, "%.2f");
		if (ImGui::Button("Reset transform")) {
			const float position[] = {0.0f, 0.0f, 0.0f};
			const float rotation[] = {0.0f, 0.0f, 0.0f};
			const float scale[] = {1.0f, 1.0f, 1.0f};
			std::copy(std::begin(position), std::end(position), settings.position);
			std::copy(std::begin(rotation), std::end(rotation),
					  settings.rotation_degrees);
			std::copy(std::begin(scale), std::end(scale), settings.scale);
		}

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
	}

	if (ImGui::Button("Reset all controls")) {
		settings = LabSettings{};
	}

	ImGui::Separator();
	ImGui::TextWrapped(
		"Scene set 0: view-projection, camera and light arrays. "
		"Shadow depth is rendered with dynamic rendering and sampled with LESS comparison.");
	ImGui::End();
}

void destroyPipelineResources() {
	auto& context = graphics::internal::context;
	if (cone_pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, cone_pipeline, nullptr);
		cone_pipeline = VK_NULL_HANDLE;
	}
	if (cone_pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, cone_pipeline_layout, nullptr);
		cone_pipeline_layout = VK_NULL_HANDLE;
	}
	if (shadow_pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
		shadow_pipeline = VK_NULL_HANDLE;
	}
	if (shadow_pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, shadow_pipeline_layout, nullptr);
		shadow_pipeline_layout = VK_NULL_HANDLE;
	}
}

void destroyConeGeometryBuffers() {
	auto& context = graphics::internal::context;
	if (cone_index_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, cone_index_buffer,
						 cone_index_allocation);
		cone_index_buffer = VK_NULL_HANDLE;
		cone_index_allocation = VK_NULL_HANDLE;
	}
	if (cone_vertex_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, cone_vertex_buffer,
						 cone_vertex_allocation);
		cone_vertex_buffer = VK_NULL_HANDLE;
		cone_vertex_allocation = VK_NULL_HANDLE;
	}
}

} // namespace

bool initialize() {
	settings = LabSettings{};
	update_clock_initialized = false;

	if (!loadAllTextures()) {
		return false;
	}
	if (!createConeVertexBuffer()) {
		destroyTextureResources();
		return false;
	}
	if (!createShadowResources()) {
		destroyShadowResources();
		destroyTextureResources();
		destroyConeGeometryBuffers();
		return false;
	}
	if (!createDescriptorResources()) {
		destroyDescriptorResources();
		destroyShadowResources();
		destroyTextureResources();
		destroyConeGeometryBuffers();
		return false;
	}
	if (!createConePipeline()) {
		destroyDescriptorResources();
		destroyShadowResources();
		destroyTextureResources();
		destroyConeGeometryBuffers();
		return false;
	}
	if (!createShadowPipeline()) {
		destroyPipelineResources();
		destroyDescriptorResources();
		destroyShadowResources();
		destroyTextureResources();
		destroyConeGeometryBuffers();
		return false;
	}

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	destroyPipelineResources();
	destroyDescriptorResources();
	destroyShadowResources();
	destroyTextureResources();
	destroyConeGeometryBuffers();
}

void update(double time) {
	if (update_clock_initialized) {
		const double frame_delta =
			std::clamp(time - previous_update_time, 0.0, 0.1);
		settings.texture_time += frame_delta;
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

	updateFrameBuffers();
	renderShadowMap(fd.command_buffer);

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
