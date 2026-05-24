#include "cuda_utils.h"
#include <cstdio>

#if !FLASH_ATTN_WITH_TORCH
namespace at {
namespace cuda {

static int GetCurrentDeviceId() {
  int device_id;
  C10_CUDA_CHECK(cudaGetDevice(&device_id));
  return device_id;
}

cudaDeviceProp* getCurrentDeviceProperties(int id) {
  if (id == -1) {
    id = GetCurrentDeviceId();
  }

  static thread_local cudaDeviceProp device_prop;
  static thread_local int cached_device_id = -1;
  if (cached_device_id != id) {
    C10_CUDA_CHECK(cudaGetDeviceProperties(&device_prop, id));
    cached_device_id = id;
  }
  return &device_prop;
}

} // namespace cuda
} // namespace at
#endif
