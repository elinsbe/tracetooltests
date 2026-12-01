// Reduced UE-style descriptor heap ray tracing test.

#include "vulkan_common.h"
#include "vulkan_raytracing_common.h"

#include "vulkan_descriptor_heap_ue_raytracing.rgen.inc"
#include "vulkan_descriptor_heap_ue_raytracing.rmiss.inc"
#include "vulkan_descriptor_heap_ue_raytracing.rchit.inc"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

struct buffer
{
	VkBuffer handle = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	VkDeviceAddress address = 0;
	VkDeviceSize size = 0;
	void* mapped = nullptr;
};

struct descriptor_heap_functions
{
	PFN_vkWriteResourceDescriptorsEXT write_resource_descriptors = nullptr;
	PFN_vkWriteSamplerDescriptorsEXT write_sampler_descriptors = nullptr;
	PFN_vkCmdBindResourceHeapEXT bind_resource_heap = nullptr;
	PFN_vkCmdBindSamplerHeapEXT bind_sampler_heap = nullptr;
	PFN_vkCmdPushDataEXT push_data = nullptr;
};

struct push_data
{
	uint32_t tlas_descriptor_index;
	uint32_t padding0;
	uint32_t output_descriptor_index;
	uint32_t padding1;
};

static VkDeviceSize align_up(VkDeviceSize value, VkDeviceSize alignment)
{
	if (alignment == 0) return value;
	return ((value + alignment - 1) / alignment) * alignment;
}

static VkDeviceAddress align_up_address(VkDeviceAddress value, VkDeviceSize alignment)
{
	if (alignment == 0) return value;
	return ((value + alignment - 1) / alignment) * alignment;
}

static buffer create_buffer(const vulkan_setup_t& vulkan, VkDeviceSize size, VkBufferUsageFlags usage, const char* name)
{
	buffer result{};
	result.size = size;

	VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr};
	buffer_info.size = size;
	buffer_info.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
	buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	check(vkCreateBuffer(vulkan.device, &buffer_info, nullptr, &result.handle));

	VkMemoryRequirements memory_requirements{};
	vkGetBufferMemoryRequirements(vulkan.device, result.handle, &memory_requirements);
	VkMemoryAllocateFlagsInfo flags_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr};
	flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
	VkMemoryAllocateInfo allocate_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags_info};
	allocate_info.allocationSize = memory_requirements.size;
	allocate_info.memoryTypeIndex = get_device_memory_type(
		memory_requirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	check(vkAllocateMemory(vulkan.device, &allocate_info, nullptr, &result.memory));
	check(vkBindBufferMemory(vulkan.device, result.handle, result.memory, 0));
	check(vkMapMemory(vulkan.device, result.memory, 0, VK_WHOLE_SIZE, 0, &result.mapped));
	assert(result.mapped);

	VkBufferDeviceAddressInfo address_info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr};
	address_info.buffer = result.handle;
	result.address = vulkan.vkGetBufferDeviceAddress(vulkan.device, &address_info);
	assert(result.address != 0);
	test_set_name(vulkan, VK_OBJECT_TYPE_BUFFER, (uint64_t)result.handle, name);
	return result;
}

static void destroy_buffer(const vulkan_setup_t& vulkan, buffer& value)
{
	if (value.mapped) vkUnmapMemory(vulkan.device, value.memory);
	if (value.handle) vkDestroyBuffer(vulkan.device, value.handle, nullptr);
	if (value.memory) testFreeMemory(vulkan, value.memory);
}

static descriptor_heap_functions load_descriptor_heap_functions(const vulkan_setup_t& vulkan)
{
	descriptor_heap_functions functions{};
	functions.write_resource_descriptors = reinterpret_cast<PFN_vkWriteResourceDescriptorsEXT>(
		vkGetDeviceProcAddr(vulkan.device, "vkWriteResourceDescriptorsEXT"));
	functions.write_sampler_descriptors = reinterpret_cast<PFN_vkWriteSamplerDescriptorsEXT>(
		vkGetDeviceProcAddr(vulkan.device, "vkWriteSamplerDescriptorsEXT"));
	functions.bind_resource_heap = reinterpret_cast<PFN_vkCmdBindResourceHeapEXT>(
		vkGetDeviceProcAddr(vulkan.device, "vkCmdBindResourceHeapEXT"));
	functions.bind_sampler_heap = reinterpret_cast<PFN_vkCmdBindSamplerHeapEXT>(
		vkGetDeviceProcAddr(vulkan.device, "vkCmdBindSamplerHeapEXT"));
	functions.push_data = reinterpret_cast<PFN_vkCmdPushDataEXT>(
		vkGetDeviceProcAddr(vulkan.device, "vkCmdPushDataEXT"));
	assert(functions.write_resource_descriptors);
	assert(functions.write_sampler_descriptors);
	assert(functions.bind_resource_heap);
	assert(functions.bind_sampler_heap);
	assert(functions.push_data);
	return functions;
}

static VkShaderModule create_shader_module(const vulkan_setup_t& vulkan, const uint8_t* code, uint32_t code_size)
{
	VkShaderModuleCreateInfo shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr};
	shader_info.codeSize = code_size;
	shader_info.pCode = reinterpret_cast<const uint32_t*>(code);
	VkShaderModule shader = VK_NULL_HANDLE;
	check(vkCreateShaderModule(vulkan.device, &shader_info, nullptr, &shader));
	return shader;
}

int main(int argc, char** argv)
{
	VkPhysicalDeviceRayTracingPipelineFeaturesKHR ray_tracing_features{
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR, nullptr};
	VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration_features{
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &ray_tracing_features};
	VkPhysicalDeviceMaintenance5FeaturesKHR maintenance5_features{
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR, &acceleration_features, VK_TRUE};
	VkPhysicalDeviceDescriptorHeapFeaturesEXT descriptor_heap_features{
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT, &maintenance5_features, VK_TRUE, VK_FALSE};
	ray_tracing_features.rayTracingPipeline = VK_TRUE;
	acceleration_features.accelerationStructure = VK_TRUE;

	vulkan_req_t reqs{};
	reqs.apiVersion = VK_API_VERSION_1_3;
	reqs.minApiVersion = VK_API_VERSION_1_3;
	reqs.required_queue_flags = VK_QUEUE_GRAPHICS_BIT;
	reqs.bufferDeviceAddress = true;
	reqs.device_extensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
	reqs.device_extensions.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
	reqs.device_extensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
	reqs.device_extensions.push_back(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
	reqs.device_extensions.push_back(VK_KHR_SPIRV_1_4_EXTENSION_NAME);
	reqs.device_extensions.push_back(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME);
	reqs.device_extensions.push_back(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
	reqs.device_extensions.push_back(VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME);
	reqs.device_extensions.push_back(VK_ARM_TRACE_HELPERS_EXTENSION_NAME);
	reqs.extension_features = reinterpret_cast<VkBaseInStructure*>(&descriptor_heap_features);
	vulkan_setup_t vulkan = test_init(argc, argv, "vulkan_descriptor_heap_ue_raytracing", reqs);
	if (!vulkan.has_trace_helpers) return 77;

	descriptor_heap_functions functions = load_descriptor_heap_functions(vulkan);
	VkPhysicalDeviceDescriptorHeapPropertiesEXT heap_properties{
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT, nullptr};
	VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &heap_properties};
	vkGetPhysicalDeviceProperties2(vulkan.physical, &properties);
	assert(heap_properties.bufferDescriptorSize > 0);
	assert(heap_properties.samplerDescriptorSize > 0);
	assert(heap_properties.bufferDescriptorSize <= UINT32_MAX);

	ray_tracing_common::Context context{};
	ray_tracing_common::SimpleAS acceleration_structure{};
	ray_tracing_common::init_context(vulkan, context);
	ray_tracing_common::build_simple_triangle_as(vulkan, context, acceleration_structure);

	const uint32_t tlas_descriptor_index = 0;
	const uint32_t output_descriptor_index = 1;
	const VkDeviceSize output_descriptor_offset = output_descriptor_index * heap_properties.bufferDescriptorSize;
	const VkDeviceSize resource_reserved_offset = align_up(
		2 * heap_properties.bufferDescriptorSize, heap_properties.resourceHeapAlignment);
	const VkDeviceSize resource_heap_size = resource_reserved_offset + heap_properties.minResourceHeapReservedRange;
	const VkDeviceSize sampler_reserved_offset = align_up(
		heap_properties.samplerDescriptorSize, heap_properties.samplerHeapAlignment);
	const VkDeviceSize sampler_heap_size = sampler_reserved_offset + heap_properties.minSamplerHeapReservedRange;
	assert(resource_heap_size <= heap_properties.maxResourceHeapSize);
	assert(sampler_heap_size <= heap_properties.maxSamplerHeapSize);

	buffer resource_heap = create_buffer(vulkan,
		resource_heap_size + std::max(heap_properties.resourceHeapAlignment, VkDeviceSize(1)) - 1,
		VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT, "ue_raytracing_resource_heap");
	buffer sampler_heap = create_buffer(vulkan,
		sampler_heap_size + std::max(heap_properties.samplerHeapAlignment, VkDeviceSize(1)) - 1,
		VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT, "ue_raytracing_sampler_heap");
	const VkDeviceAddress resource_heap_base = align_up_address(resource_heap.address, heap_properties.resourceHeapAlignment);
	const VkDeviceAddress sampler_heap_base = align_up_address(sampler_heap.address, heap_properties.samplerHeapAlignment);
	const VkDeviceSize resource_heap_map_offset = resource_heap_base - resource_heap.address;
	const VkDeviceSize sampler_heap_map_offset = sampler_heap_base - sampler_heap.address;
	assert(resource_heap_map_offset + resource_heap_size <= resource_heap.size);
	assert(sampler_heap_map_offset + sampler_heap_size <= sampler_heap.size);

	buffer output = create_buffer(vulkan, sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "ue_raytracing_output");
	*static_cast<uint32_t*>(output.mapped) = 0;
	testFlushMemory(vulkan, output.memory, 0, output.size);

	VkDeviceAddressRangeEXT tlas_range{acceleration_structure.tlas.address.deviceAddress, 0};
	VkResourceDescriptorInfoEXT tlas_descriptor{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT, nullptr};
	tlas_descriptor.type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
	tlas_descriptor.data.pAddressRange = &tlas_range;
	VkHostAddressRangeEXT tlas_descriptor_range{};
	tlas_descriptor_range.address = static_cast<uint8_t*>(resource_heap.mapped) + resource_heap_map_offset;
	tlas_descriptor_range.size = static_cast<size_t>(heap_properties.bufferDescriptorSize);
	check(functions.write_resource_descriptors(vulkan.device, 1, &tlas_descriptor, &tlas_descriptor_range));

	VkDeviceAddressRangeEXT output_range{output.address, output.size};
	VkResourceDescriptorInfoEXT output_descriptor{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT, nullptr};
	output_descriptor.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	output_descriptor.data.pAddressRange = &output_range;
	VkHostAddressRangeEXT output_descriptor_range{};
	output_descriptor_range.address = static_cast<uint8_t*>(resource_heap.mapped) + resource_heap_map_offset + output_descriptor_offset;
	output_descriptor_range.size = static_cast<size_t>(heap_properties.bufferDescriptorSize);
	check(functions.write_resource_descriptors(vulkan.device, 1, &output_descriptor, &output_descriptor_range));

	VkSamplerCreateInfo sampler_info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr};
	sampler_info.magFilter = VK_FILTER_NEAREST;
	sampler_info.minFilter = VK_FILTER_NEAREST;
	sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
	sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	sampler_info.maxLod = 1.0f;
	VkHostAddressRangeEXT sampler_descriptor_range{};
	sampler_descriptor_range.address = static_cast<uint8_t*>(sampler_heap.mapped) + sampler_heap_map_offset;
	sampler_descriptor_range.size = static_cast<size_t>(heap_properties.samplerDescriptorSize);
	check(functions.write_sampler_descriptors(vulkan.device, 1, &sampler_info, &sampler_descriptor_range));

	testFlushMemoryDescriptors(vulkan, resource_heap.memory, 0, resource_heap.size,
		{resource_heap_map_offset, resource_heap_map_offset + output_descriptor_offset},
		{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, true,
		{VK_MARKING_TYPE_DESCRIPTOR_ARM, VK_MARKING_TYPE_DESCRIPTOR_ARM});
	testFlushMemoryDescriptors(vulkan, sampler_heap.memory, 0, sampler_heap.size,
		{sampler_heap_map_offset}, {VK_DESCRIPTOR_TYPE_SAMPLER}, true,
		{VK_MARKING_TYPE_DESCRIPTOR_ARM});

	VkShaderModule raygen_shader = create_shader_module(vulkan,
		vulkan_descriptor_heap_ue_raytracing_raygen_spirv, vulkan_descriptor_heap_ue_raytracing_raygen_spirv_len);
	VkShaderModule miss_shader = create_shader_module(vulkan,
		vulkan_descriptor_heap_ue_raytracing_miss_spirv, vulkan_descriptor_heap_ue_raytracing_miss_spirv_len);
	VkShaderModule hit_shader = create_shader_module(vulkan,
		vulkan_descriptor_heap_ue_raytracing_closesthit_spirv, vulkan_descriptor_heap_ue_raytracing_closesthit_spirv_len);

	std::array<VkDescriptorSetAndBindingMappingEXT, 2> mappings{};
	mappings[0].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
	mappings[0].descriptorSet = 2;
	mappings[0].firstBinding = 0;
	mappings[0].bindingCount = 1;
	mappings[0].resourceMask = VK_SPIRV_RESOURCE_TYPE_ACCELERATION_STRUCTURE_BIT_EXT;
	mappings[0].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT;
	mappings[0].sourceData.pushIndex.heapOffset = 0;
	mappings[0].sourceData.pushIndex.pushOffset = 32;
	mappings[0].sourceData.pushIndex.heapIndexStride = static_cast<uint32_t>(heap_properties.bufferDescriptorSize);
	mappings[1].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
	mappings[1].descriptorSet = 2;
	mappings[1].firstBinding = 1;
	mappings[1].bindingCount = 1;
	mappings[1].resourceMask = VK_SPIRV_RESOURCE_TYPE_READ_WRITE_STORAGE_BUFFER_BIT_EXT;
	mappings[1].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT;
	mappings[1].sourceData.pushIndex.heapOffset = 0;
	mappings[1].sourceData.pushIndex.pushOffset = 40;
	mappings[1].sourceData.pushIndex.heapIndexStride = static_cast<uint32_t>(heap_properties.bufferDescriptorSize);
	VkShaderDescriptorSetAndBindingMappingInfoEXT mapping_info{
		VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT, nullptr,
		static_cast<uint32_t>(mappings.size()), mappings.data()};

	std::array<VkPipelineShaderStageCreateInfo, 3> shader_stages{};
	shader_stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	shader_stages[0].pNext = &mapping_info;
	shader_stages[0].stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
	shader_stages[0].module = raygen_shader;
	shader_stages[0].pName = "main";
	shader_stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	shader_stages[1].stage = VK_SHADER_STAGE_MISS_BIT_KHR;
	shader_stages[1].module = miss_shader;
	shader_stages[1].pName = "main";
	shader_stages[2].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	shader_stages[2].stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
	shader_stages[2].module = hit_shader;
	shader_stages[2].pName = "main";

	std::array<VkRayTracingShaderGroupCreateInfoKHR, 3> shader_groups{};
	shader_groups[0].sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
	shader_groups[0].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	shader_groups[0].generalShader = 0;
	shader_groups[0].closestHitShader = VK_SHADER_UNUSED_KHR;
	shader_groups[0].anyHitShader = VK_SHADER_UNUSED_KHR;
	shader_groups[0].intersectionShader = VK_SHADER_UNUSED_KHR;
	shader_groups[1].sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
	shader_groups[1].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	shader_groups[1].generalShader = 1;
	shader_groups[1].closestHitShader = VK_SHADER_UNUSED_KHR;
	shader_groups[1].anyHitShader = VK_SHADER_UNUSED_KHR;
	shader_groups[1].intersectionShader = VK_SHADER_UNUSED_KHR;
	shader_groups[2].sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
	shader_groups[2].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
	shader_groups[2].generalShader = VK_SHADER_UNUSED_KHR;
	shader_groups[2].closestHitShader = 2;
	shader_groups[2].anyHitShader = VK_SHADER_UNUSED_KHR;
	shader_groups[2].intersectionShader = VK_SHADER_UNUSED_KHR;

	VkPipelineCreateFlags2CreateInfo flags_info{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, nullptr};
	flags_info.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
	VkRayTracingPipelineCreateInfoKHR pipeline_info{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR, &flags_info};
	pipeline_info.stageCount = static_cast<uint32_t>(shader_stages.size());
	pipeline_info.pStages = shader_stages.data();
	pipeline_info.groupCount = static_cast<uint32_t>(shader_groups.size());
	pipeline_info.pGroups = shader_groups.data();
	pipeline_info.maxPipelineRayRecursionDepth = 1;
	pipeline_info.layout = VK_NULL_HANDLE;
	VkPipeline pipeline = VK_NULL_HANDLE;
	check(context.functions.vkCreateRayTracingPipelinesKHR(
		vulkan.device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline));

	const uint32_t handle_size = vulkan.device_ray_tracing_pipeline_properties.shaderGroupHandleSize;
	const uint32_t handle_alignment = vulkan.device_ray_tracing_pipeline_properties.shaderGroupHandleAlignment;
	const uint32_t base_alignment = vulkan.device_ray_tracing_pipeline_properties.shaderGroupBaseAlignment;
	const uint32_t entry_size = static_cast<uint32_t>(aligned_size(handle_size, handle_alignment));
	const uint32_t raygen_offset = 0;
	const uint32_t miss_offset = static_cast<uint32_t>(aligned_size(raygen_offset + entry_size, base_alignment));
	const uint32_t hit_offset = static_cast<uint32_t>(aligned_size(miss_offset + entry_size, base_alignment));
	const uint32_t sbt_size = hit_offset + entry_size;
	std::vector<uint8_t> handles(3 * handle_size);
	check(context.functions.vkGetRayTracingShaderGroupHandlesKHR(
		vulkan.device, pipeline, 0, 3, handles.size(), handles.data()));
	acceleration_structures::Buffer sbt = acceleration_structures::prepare_buffer(vulkan, sbt_size, nullptr,
		VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	uint8_t* sbt_mapped = nullptr;
	check(vkMapMemory(vulkan.device, sbt.memory, 0, sbt_size, 0, reinterpret_cast<void**>(&sbt_mapped)));
	memcpy(sbt_mapped + raygen_offset, handles.data(), handle_size);
	memcpy(sbt_mapped + miss_offset, handles.data() + handle_size, handle_size);
	memcpy(sbt_mapped + hit_offset, handles.data() + 2 * handle_size, handle_size);
	testFlushMemoryShaderGroupHandles(vulkan, sbt.memory, 0, sbt_size,
		{raygen_offset, miss_offset, hit_offset},
		{VK_SHADER_GROUP_SHADER_GENERAL_KHR, VK_SHADER_GROUP_SHADER_GENERAL_KHR, VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR});
	vkUnmapMemory(vulkan.device, sbt.memory);
	const VkDeviceAddress sbt_address = acceleration_structures::get_buffer_device_address(vulkan, sbt.handle);
	assert((sbt_address & (base_alignment - 1)) == 0);
	VkStridedDeviceAddressRegionKHR raygen_region{sbt_address + raygen_offset, entry_size, entry_size};
	VkStridedDeviceAddressRegionKHR miss_region{sbt_address + miss_offset, entry_size, entry_size};
	VkStridedDeviceAddressRegionKHR hit_region{sbt_address + hit_offset, entry_size, entry_size};
	VkStridedDeviceAddressRegionKHR callable_region{};

	VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr};
	check(vkResetCommandBuffer(context.command_buffer, 0));
	check(vkBeginCommandBuffer(context.command_buffer, &begin_info));
	VkBindHeapInfoEXT sampler_bind_info{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT, nullptr};
	sampler_bind_info.heapRange = {sampler_heap_base, sampler_heap_size};
	sampler_bind_info.reservedRangeOffset = sampler_reserved_offset;
	sampler_bind_info.reservedRangeSize = heap_properties.minSamplerHeapReservedRange;
	functions.bind_sampler_heap(context.command_buffer, &sampler_bind_info);
	VkBindHeapInfoEXT resource_bind_info{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT, nullptr};
	resource_bind_info.heapRange = {resource_heap_base, resource_heap_size};
	resource_bind_info.reservedRangeOffset = resource_reserved_offset;
	resource_bind_info.reservedRangeSize = heap_properties.minResourceHeapReservedRange;
	functions.bind_resource_heap(context.command_buffer, &resource_bind_info);

	push_data push_values{tlas_descriptor_index, 0, output_descriptor_index, 0};
	std::array<VkMarkingTypeARM, 2> marking_types = {
		VK_MARKING_TYPE_DESCRIPTOR_OFFSET_ARM,
		VK_MARKING_TYPE_DESCRIPTOR_OFFSET_ARM,
	};
	std::array<VkMarkingSubTypeARM, 2> sub_types{};
	sub_types[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
	sub_types[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	std::array<VkDeviceSize, 2> marked_offsets = {
		offsetof(push_data, tlas_descriptor_index),
		offsetof(push_data, output_descriptor_index),
	};
	VkMarkedOffsetsARM markings{VK_STRUCTURE_TYPE_MARKED_OFFSETS_ARM, nullptr};
	markings.count = static_cast<uint32_t>(marking_types.size());
	markings.pMarkingTypes = marking_types.data();
	markings.pSubTypes = sub_types.data();
	markings.pOffsets = marked_offsets.data();
	VkPushDataInfoEXT push_info{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT, &markings};
	push_info.offset = 32;
	push_info.data.address = &push_values;
	push_info.data.size = sizeof(push_values);
	functions.push_data(context.command_buffer, &push_info);

	vkCmdBindPipeline(context.command_buffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipeline);
	context.functions.vkCmdTraceRaysKHR(context.command_buffer, &raygen_region, &miss_region, &hit_region, &callable_region, 1, 1, 1);
	VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr};
	barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
	vkCmdPipelineBarrier(context.command_buffer, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, VK_PIPELINE_STAGE_HOST_BIT,
		0, 1, &barrier, 0, nullptr, 0, nullptr);
	check(vkEndCommandBuffer(context.command_buffer));

	bench_start_iteration(vulkan.bench);
	VkSubmitInfo submit_info{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr};
	submit_info.commandBufferCount = 1;
	submit_info.pCommandBuffers = &context.command_buffer;
	check(vkQueueSubmit(context.queue, 1, &submit_info, VK_NULL_HANDLE));
	check(vkQueueWaitIdle(context.queue));
	bench_stop_iteration(vulkan.bench);

	if (vulkan.vkAssertBuffer)
	{
		VkUpdateBufferInfoARM assert_info{VK_STRUCTURE_TYPE_UPDATE_BUFFER_INFO_ARM, nullptr};
		assert_info.dstBuffer = output.handle;
		assert_info.dataSize = output.size;
		uint32_t checksum = 0;
		check(vulkan.vkAssertBuffer(vulkan.device, &assert_info, &checksum, "UE ray tracing output"));
	}
	if (get_env_int("TOOLSTEST_NULL_RUN", 0) == 0) assert(*static_cast<uint32_t*>(output.mapped) == 42);

	vkFreeMemory(vulkan.device, sbt.memory, nullptr);
	vkDestroyBuffer(vulkan.device, sbt.handle, nullptr);
	vkDestroyPipeline(vulkan.device, pipeline, nullptr);
	vkDestroyShaderModule(vulkan.device, hit_shader, nullptr);
	vkDestroyShaderModule(vulkan.device, miss_shader, nullptr);
	vkDestroyShaderModule(vulkan.device, raygen_shader, nullptr);
	destroy_buffer(vulkan, output);
	destroy_buffer(vulkan, sampler_heap);
	destroy_buffer(vulkan, resource_heap);
	ray_tracing_common::destroy_simple_triangle_as(vulkan, context, acceleration_structure);
	ray_tracing_common::destroy_context(vulkan, context);
	test_done(vulkan);
	return 0;
}
