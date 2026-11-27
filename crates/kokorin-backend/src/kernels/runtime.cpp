#include "common.hpp"

// Tracked device memory allocated through kokorin_hip_malloc / kokorin_hip_free.
static std::atomic<size_t> g_tracked_device_bytes{0};
static std::mutex g_tracked_mu;
static std::unordered_map<void*, size_t> g_tracked_allocs;

void track_alloc(void* ptr, size_t bytes) {
    std::lock_guard<std::mutex> lock(g_tracked_mu);
    g_tracked_allocs[ptr] = bytes;
    g_tracked_device_bytes.fetch_add(bytes, std::memory_order_relaxed);
}

void track_free(void* ptr) {
    size_t bytes = 0;
    {
        std::lock_guard<std::mutex> lock(g_tracked_mu);
        auto it = g_tracked_allocs.find(ptr);
        if (it == g_tracked_allocs.end()) return;
        bytes = it->second;
        g_tracked_allocs.erase(it);
    }
    g_tracked_device_bytes.fetch_sub(bytes, std::memory_order_relaxed);
}

size_t kokorin_hip_tracked_device_bytes(void) {
    return g_tracked_device_bytes.load(std::memory_order_relaxed);
}

static thread_local std::string g_last_error = "";

void set_last_error(const std::string& err) {
    g_last_error = err;
}

void set_hip_error(hipError_t err, const char* context) {
    if (err != hipSuccess) {
        g_last_error = std::string(context) + ": " + hipGetErrorString(err);
    }
}

extern "C" {

const char* kokorin_hip_get_last_error_string(void) {
    return g_last_error.c_str();
}

int kokorin_hip_get_device_count(int* count) {
    if (!count) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    hipError_t err = hipGetDeviceCount(count);
    if (err != hipSuccess) {
        set_hip_error(err, "hipGetDeviceCount");
        return KOKORIN_HIP_ERROR_NO_DEVICE;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_get_device_info(
    int device_id,
    char* name,
    int name_len,
    char* gcn_arch,
    int gcn_len,
    size_t* total_mem,
    size_t* free_mem,
    int* warp_size,
    int* mp_count)
{
    hipDeviceProp_t prop;
    hipError_t err = hipGetDeviceProperties(&prop, device_id);
    if (err != hipSuccess) {
        set_hip_error(err, "hipGetDeviceProperties");
        return KOKORIN_HIP_ERROR_INVALID_DEVICE;
    }

    if (name && name_len > 0) {
        strncpy(name, prop.name, name_len - 1);
        name[name_len - 1] = '\0';
    }

    if (gcn_arch && gcn_len > 0) {
        strncpy(gcn_arch, prop.gcnArchName, gcn_len - 1);
        gcn_arch[gcn_len - 1] = '\0';
    }

    if (warp_size) *warp_size = prop.warpSize;
    if (mp_count) *mp_count = prop.multiProcessorCount;
    if (total_mem) *total_mem = prop.totalGlobalMem;

    if (free_mem) {
        int cur_dev = 0;
        hipGetDevice(&cur_dev);
        hipSetDevice(device_id);
        size_t free_bytes = 0, total_bytes = 0;
        hipError_t mem_err = hipMemGetInfo(&free_bytes, &total_bytes);
        if (mem_err == hipSuccess) {
            *free_mem = free_bytes;
        } else {
            *free_mem = 0;
        }
        hipSetDevice(cur_dev);
    }

    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_set_device(int device_id) {
    hipError_t err = hipSetDevice(device_id);
    if (err != hipSuccess) {
        set_hip_error(err, "hipSetDevice");
        return KOKORIN_HIP_ERROR_INVALID_DEVICE;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_device_synchronize(void) {
    hipError_t err = hipDeviceSynchronize();
    if (err != hipSuccess) {
        set_hip_error(err, "hipDeviceSynchronize");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_stream_create(void** stream) {
    if (!stream) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    hipStream_t s;
    hipError_t err = hipStreamCreate(&s);
    if (err != hipSuccess) {
        set_hip_error(err, "hipStreamCreate");
        return KOKORIN_HIP_ERROR_UNKNOWN;
    }
    *stream = reinterpret_cast<void*>(s);
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_stream_create_non_blocking(void** stream) {
    if (!stream) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    hipStream_t s;
    hipError_t err = hipStreamCreateWithFlags(&s, hipStreamNonBlocking);
    if (err != hipSuccess) {
        set_hip_error(err, "hipStreamCreateWithFlags");
        return KOKORIN_HIP_ERROR_UNKNOWN;
    }
    *stream = reinterpret_cast<void*>(s);
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_stream_destroy(void* stream) {
    if (!stream) return KOKORIN_HIP_SUCCESS;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    hipError_t err = hipStreamDestroy(s);
    if (err != hipSuccess) {
        set_hip_error(err, "hipStreamDestroy");
        return KOKORIN_HIP_ERROR_UNKNOWN;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_stream_synchronize(void* stream) {
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    hipError_t err = hipStreamSynchronize(s);
    if (err != hipSuccess) {
        set_hip_error(err, "hipStreamSynchronize");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_malloc(void** ptr, size_t size_bytes) {
    if (!ptr) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (size_bytes == 0) {
        *ptr = nullptr;
        return KOKORIN_HIP_SUCCESS;
    }
    hipError_t err = hipMalloc(ptr, size_bytes);
    if (err != hipSuccess) {
        set_hip_error(err, "hipMalloc");
        return KOKORIN_HIP_ERROR_MEMORY_ALLOCATION;
    }
    track_alloc(*ptr, size_bytes);
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_free(void* ptr) {
    if (!ptr) return KOKORIN_HIP_SUCCESS;
    hipError_t err = hipFree(ptr);
    if (err != hipSuccess) {
        set_hip_error(err, "hipFree");
        return KOKORIN_HIP_ERROR_UNKNOWN;
    }
    track_free(ptr);
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_host_malloc(void** ptr, size_t size_bytes) {
    if (!ptr) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    if (size_bytes == 0) {
        *ptr = nullptr;
        return KOKORIN_HIP_SUCCESS;
    }
    hipError_t err = hipHostMalloc(ptr, size_bytes, hipHostMallocDefault);
    if (err != hipSuccess) {
        set_hip_error(err, "hipHostMalloc");
        return KOKORIN_HIP_ERROR_MEMORY_ALLOCATION;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_host_free(void* ptr) {
    if (!ptr) return KOKORIN_HIP_SUCCESS;
    hipError_t err = hipHostFree(ptr);
    if (err != hipSuccess) {
        set_hip_error(err, "hipHostFree");
        return KOKORIN_HIP_ERROR_UNKNOWN;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_get_device_memory(size_t* free_mem, size_t* total_mem) {
    if (!free_mem && !total_mem) return KOKORIN_HIP_ERROR_INVALID_VALUE;
    size_t f = 0, t = 0;
    hipError_t err = hipMemGetInfo(&f, &t);
    if (err != hipSuccess) {
        set_hip_error(err, "hipMemGetInfo");
        return KOKORIN_HIP_ERROR_UNKNOWN;
    }
    if (free_mem) *free_mem = f;
    if (total_mem) *total_mem = t;
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_memcpy_h2d(void* dst, const void* src, size_t size_bytes, void* stream) {
    if (size_bytes == 0) return KOKORIN_HIP_SUCCESS;
    if (!dst || !src) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    hipError_t err;
    if (stream) {
        hipStream_t s = reinterpret_cast<hipStream_t>(stream);
        err = hipMemcpyAsync(dst, src, size_bytes, hipMemcpyHostToDevice, s);
    } else {
        err = hipMemcpy(dst, src, size_bytes, hipMemcpyHostToDevice);
    }

    if (err != hipSuccess) {
        set_hip_error(err, "hipMemcpyH2D");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_memcpy_d2h(void* dst, const void* src, size_t size_bytes, void* stream) {
    if (size_bytes == 0) return KOKORIN_HIP_SUCCESS;
    if (!dst || !src) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    hipError_t err;
    if (stream) {
        hipStream_t s = reinterpret_cast<hipStream_t>(stream);
        err = hipMemcpyAsync(dst, src, size_bytes, hipMemcpyDeviceToHost, s);
    } else {
        err = hipMemcpy(dst, src, size_bytes, hipMemcpyDeviceToHost);
    }

    if (err != hipSuccess) {
        set_hip_error(err, "hipMemcpyD2H");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

int kokorin_hip_memcpy_d2d(void* dst, const void* src, size_t size_bytes, void* stream) {
    if (size_bytes == 0) return KOKORIN_HIP_SUCCESS;
    if (!dst || !src) return KOKORIN_HIP_ERROR_INVALID_VALUE;

    hipError_t err;
    if (stream) {
        hipStream_t s = reinterpret_cast<hipStream_t>(stream);
        err = hipMemcpyAsync(dst, src, size_bytes, hipMemcpyDeviceToDevice, s);
    } else {
        err = hipMemcpy(dst, src, size_bytes, hipMemcpyDeviceToDevice);
    }

    if (err != hipSuccess) {
        set_hip_error(err, "hipMemcpyD2D");
        return KOKORIN_HIP_ERROR_LAUNCH_FAILED;
    }
    return KOKORIN_HIP_SUCCESS;
}

} // extern "C"
