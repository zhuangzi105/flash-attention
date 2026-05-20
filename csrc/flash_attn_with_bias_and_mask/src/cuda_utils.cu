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
  FMHA_CHECK_CUDA(cudaGetDeviceProperties(&device_prop, id));
  return &device_prop;
}
