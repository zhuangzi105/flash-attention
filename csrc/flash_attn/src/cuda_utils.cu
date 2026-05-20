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
  C10_CUDA_CHECK(cudaGetDeviceProperties(&device_prop, id));
  return &device_prop;
}

} // namespace cuda
} // namespace at
#endif
