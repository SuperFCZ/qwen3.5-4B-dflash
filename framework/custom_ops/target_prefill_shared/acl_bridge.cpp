// Typed adapters for the public CANN API. One Python worker owns a device context and its two OMs.
#include <acl/acl.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>

namespace {
thread_local std::string operation;
}

// The caller keeps the workspace and every registered external allocation alive until after unload.
extern "C" aclError sw_load(const char* path, void* work, size_t work_bytes, size_t count,
                            const char* const* names, void* const* addresses,
                            const size_t* sizes, uint32_t* id) {
    operation = "aclmdlLoadFromFileWithMem";
    if (!count) return aclmdlLoadFromFileWithMem(path, id, work, work_bytes, nullptr, 0);
    operation = "aclmdlCreateConfigHandle";
    std::unique_ptr<aclmdlConfigHandle, decltype(&aclmdlDestroyConfigHandle)> config(
        aclmdlCreateConfigHandle(), aclmdlDestroyConfigHandle);
    if (!config) return ACL_ERROR_INVALID_PARAM;
    const size_t type = ACL_MDL_LOAD_FROM_FILE_WITH_MEM;
    auto set = [&](aclmdlConfigAttr attr, const auto& value, const char* label) {
        operation = label;
        return aclmdlSetConfigOpt(config.get(), attr, &value, sizeof(value));
    };
    auto rc = set(ACL_MDL_LOAD_TYPE_SIZET, type, "load type");
    if (rc != ACL_SUCCESS) return rc;
    rc = set(ACL_MDL_PATH_PTR, path, "OM path");
    if (rc != ACL_SUCCESS) return rc;
    rc = set(ACL_MDL_WORKSPACE_ADDR_PTR, work, "shared workspace address");
    if (rc != ACL_SUCCESS) return rc;
    rc = set(ACL_MDL_WORKSPACE_SIZET, work_bytes, "shared workspace bytes");
    if (rc != ACL_SUCCESS) return rc;
    for (size_t i = 0; i < count; ++i) {
        operation = std::string("aclmdlSetExternalWeightAddress ") + names[i];
        rc = aclmdlSetExternalWeightAddress(config.get(), names[i], addresses[i], sizes[i]);
        if (rc != ACL_SUCCESS) return rc;
    }
    operation = "aclmdlLoadWithConfig";
    return aclmdlLoadWithConfig(config.get(), id);
}

extern "C" const char* sw_operation() { return operation.c_str(); }
extern "C" aclError sw_alloc(void** p, size_t bytes, int huge) {
    return aclrtMalloc(p, bytes, huge ? ACL_MEM_MALLOC_HUGE_FIRST : ACL_MEM_MALLOC_NORMAL_ONLY);
}
extern "C" aclError sw_info(int hbm, size_t* available, size_t* total) {
    return aclrtGetMemInfo(hbm ? ACL_HBM_MEM : ACL_DDR_MEM, available, total);
}
extern "C" aclError sw_copy(void* dst, const void* src, size_t bytes, int upload) {
    return aclrtMemcpy(dst, bytes, src, bytes, upload ? ACL_MEMCPY_HOST_TO_DEVICE : ACL_MEMCPY_DEVICE_TO_HOST);
}
extern "C" aclError sw_dims(const aclmdlDesc* desc, int output, size_t index, int64_t* dims,
                            size_t capacity, size_t* rank) {
    aclmdlIODims shape{};
    auto rc = output ? aclmdlGetOutputDims(desc, index, &shape) : aclmdlGetInputDims(desc, index, &shape);
    if (rc != ACL_SUCCESS) return rc;
    if (shape.dimCount > capacity) return ACL_ERROR_INVALID_PARAM;
    *rank = shape.dimCount;
    std::copy_n(shape.dims, *rank, dims);
    return ACL_SUCCESS;
}
