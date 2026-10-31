/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * License for AMD contributions = MIT. See LICENSE for more information
 ************************************************************************/

#include <hip/hip_runtime.h>

#include <transformer_engine/transformer_engine.h>

// gfx1100 build of Transformer Engine v2.10 (ROCm) without Composable Kernel.
// cublaslt_gemm treats a false return as "use hipBLASLt".
// Replace transformer_engine/common/gemm/ck_grouped_gemm.cpp with this file
// before the ROCm build. Hipify will regenerate the _hip.cpp from it.
bool ck_tile_grouped_gemm(const NVTETensor*,
                          const NVTETensor*,
                          NVTETensor*,
                          int,
                          bool,
                          bool,
                          NVTETensor*,
                          bool,
                          hipStream_t) {
  return false;
}
