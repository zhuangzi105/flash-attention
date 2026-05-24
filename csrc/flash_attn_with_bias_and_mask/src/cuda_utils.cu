#include "cuda_utils.h"

static int GetCurrentDeviceId() {
  int device_id;
  FMHA_CHECK_CUDA(cudaGetDevice(&device_id));
  return device_id;
}

cudaDeviceProp* GetDeviceProperties(int id) {
  if (id == -1) {
    id = GetCurrentDeviceId();
  }

  static thread_local cudaDeviceProp device_prop;
  static thread_local int cached_device_id = -1;
  if (cached_device_id != id) {
    FMHA_CHECK_CUDA(cudaGetDeviceProperties(&device_prop, id));
    cached_device_id = id;
  }
  return &device_prop;
}
