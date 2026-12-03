// Typed adapters for the public CANN API. One Python worker owns a device context and its two OMs.
#include "../../runtime/cpp/include/qwen35_dflash/external_weights.hpp"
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
    return qwen35::dflash::LoadWithExternalWeights(path, work, work_bytes, count, names, addresses, sizes, id, operation);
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
