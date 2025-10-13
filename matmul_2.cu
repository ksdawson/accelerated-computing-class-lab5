#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <cuda_pipeline_primitives.h>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

void cuda_check(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        std::cerr << "CUDA error at " << file << ":" << line << ": "
                  << cudaGetErrorString(code) << std::endl;
        exit(1);
    }
}

#define CUDA_CHECK(x) \
    do { \
        cuda_check((x), __FILE__, __LINE__); \
    } while (0)

__device__ inline void cp_async4(void *smem_ptr, const void *glob_ptr) {
    const int BYTES = 16;
    uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "{\n"
        "   cp.async.cg.shared.global [%0], [%1], %2;\n"
        "}\n" ::"r"(smem),
        "l"(glob_ptr),
        "n"(BYTES));
}

__device__ __forceinline__ void async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N> __device__ __forceinline__ void async_wait_pending() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

////////////////////////////////////////////////////////////////////////////////
// CPU Reference Implementation (Too slow to actually run!)
//
// void matmul_cpu_naive(
//     int32_t size_i,
//     int32_t size_j,
//     int32_t size_k,
//     float const *a,
//     float const *b,
//     float *c) {
//     for (int32_t i = 0; i < size_i; ++i) {
//         for (int32_t j = 0; j < size_j; ++j) {
//             float sum = 0.0;
//             for (int32_t k = 0; k < size_k; ++k) {
//                 sum += a[i * size_k + k] * b[k * size_j + j];
//             }
//             c[i * size_j + j] = sum;
//         }
//     }
// }

/// <--- your code here --->

// OPTIONAL: Uncomment this block to include your kernel implementation
// from Lab 4 for easy comparison.

////////////////////////////////////////////////////////////////////////////////
// GPU Implementation with Reuse in L1/Shmem and Registers (Baseline from Lab 4)

#define HAS_LAB_4_BASELINE_IMPL // <~~ keep this line if you want to benchmark your Lab 4 kernel!

__device__ void transpose_buffer(
    float *dst, uint32_t dst_width,
    uint32_t num_items, float4 *tmp4
) {
    // Vectorize dst
    float4 *dst4 = reinterpret_cast<float4*>(dst);
    const uint32_t dst_vec_width = dst_width / 4;
    // Vector load entire buffer into registers
    for (uint32_t idx = threadIdx.x; idx < num_items / 4; idx += blockDim.x) {
        const uint32_t i = idx / dst_vec_width;
        const uint32_t j = idx % dst_vec_width;
        tmp4[idx / blockDim.x] = dst4[i * dst_vec_width + j];
    }
    __syncthreads();
    // Scalar store buffer back to SMEM transposed
    const uint32_t dst_height = num_items / dst_width + 1;
    for (uint32_t idx = threadIdx.x; idx < num_items / 4; idx += blockDim.x) {
        const uint32_t i = idx / dst_vec_width;
        const uint32_t j = (idx % dst_vec_width) * 4;
        dst[(j + 0) * dst_height + i] = tmp4[idx / blockDim.x].x;
        dst[(j + 1) * dst_height + i] = tmp4[idx / blockDim.x].y;
        dst[(j + 2) * dst_height + i] = tmp4[idx / blockDim.x].z;
        dst[(j + 3) * dst_height + i] = tmp4[idx / blockDim.x].w;
    }
    __syncthreads();
}
__device__ void load_buffer(
    const float *src, uint32_t src_width,
    float *dst, uint32_t dst_width,
    uint32_t num_items
) {
    const float4 *src4 = reinterpret_cast<const float4*>(src);
    float4 *dst4 = reinterpret_cast<float4*>(dst);
    const uint32_t src_vec_width = src_width / 4;
    const uint32_t dst_vec_width = dst_width / 4;
    for (uint32_t idx = threadIdx.x; idx < num_items / 4; idx += blockDim.x) {
        // Compute 2D index in terms of float4s
        const uint32_t i = idx / dst_vec_width;
        const uint32_t j = idx % dst_vec_width;
        // Vectorized load and store
        float4 val = src4[i * src_vec_width + j];
        dst4[i * dst_vec_width + j] = val;
    }
    __syncthreads();
}
__device__ void load_buffer_async(
    float const *src, uint32_t src_width, 
    float *dst, const uint32_t dst_width,
    uint32_t num_items
) {
    for (uint32_t idx = threadIdx.x; idx < num_items / 4; idx += blockDim.x) {
        // Get index to copy
        const uint32_t flat_idx = idx * 4;
        const uint32_t i = flat_idx / dst_width;
        const uint32_t j = flat_idx % dst_width;
        // Copy mem over
        __pipeline_memcpy_async(&dst[i * dst_width + j], &src[i * src_width + j], sizeof(float4), 0);
    }
    __pipeline_commit();
}

namespace matmul_l1_reg {

template <
    uint32_t TH, uint32_t TW, // SM tile size
    uint32_t AH, uint32_t AW, // A in SMEM tile size
    uint32_t BH, uint32_t BW, // B in SMEM tile size
    uint32_t CH, uint32_t CW  // C in registers tile size
>
__device__ void matmul_l1_reg_tile(
    const uint32_t size_i, const uint32_t size_j, const uint32_t size_k, // Matrix dimensions
    float const *a, float const *b, float *c, // Matrices in GMEM
    float *local_a, float *local_b, float *local_a_stage, float *local_b_stage // Matrices in SRAM
) {
    // Each thread gets a c_ij block in the tile
    const uint32_t start_i = (threadIdx.x / (TW / CW)) * CH;
    const uint32_t start_j = (threadIdx.x % (TW / CW)) * CW;

    // Keep c_ik's in local registers
    float local_c_ik[CH * CW] = {0.0f};

    // Load compute buffer
    load_buffer(a, size_k, local_a, AW, AH * AW);
    load_buffer(b, size_j, local_b, BW, BH * BW);

    // Iterate over local buffers
    for (uint32_t idx = 0; idx < size_k / AW - 1; ++idx) { // Note: AW = BH
        // Move global buffers
        a += AW;
        b += BH * size_j;

        // Load stage buffer
        load_buffer_async(a, size_k, local_a_stage, AW, AH * AW);
        load_buffer_async(b, size_j, local_b_stage, BW, BH * BW);

        // Iterate over a_i, b_k
        #pragma unroll
        for (uint32_t k = 0; k < AW; ++k) {
            const uint32_t b_k_offset = k * BW + start_j;
            #pragma unroll
            for (uint32_t j = 0; j < CW; ++j) {
                const float tmp = local_b[b_k_offset + j];
                #pragma unroll
                for (uint32_t i = 0; i < CH; ++i) {
                    local_c_ik[i * CW + j] += local_a[(start_i + i) * AW + k] * tmp;
                }
            }
        }

        // Swap double buffers
        __pipeline_wait_prior(0);
        __syncthreads();
        std::swap(local_a, local_a_stage);
        std::swap(local_b, local_b_stage);
    }
    // Process last block
    #pragma unroll
    for (uint32_t k = 0; k < AW; ++k) {
        const uint32_t b_k_offset = k * BW + start_j;
        #pragma unroll
        for (uint32_t j = 0; j < CW; ++j) {
            const float tmp = local_b[b_k_offset + j];
            #pragma unroll
            for (uint32_t i = 0; i < CH; ++i) {
                local_c_ik[i * CW + j] += local_a[(start_i + i) * AW + k] * tmp;
            }
        }
    }

    // Write back to main memory at the end
    #pragma unroll
    for (uint32_t c_ik_idx = 0; c_ik_idx < CH * CW; ++c_ik_idx) {
        const uint32_t i = start_i + c_ik_idx / CW;
        const uint32_t j = start_j + c_ik_idx % CW;
        c[i * size_j + j] = local_c_ik[c_ik_idx];
    }

    // Make sure the whole tile is done before moving on
    __syncthreads();
}

template <
    uint32_t TH, uint32_t TW, // SM tile size
    uint32_t AH, uint32_t AW, // A in SMEM tile size
    uint32_t BH, uint32_t BW, // B in SMEM tile size
    uint32_t CH, uint32_t CW  // C in registers tile size
>
__launch_bounds__(1024)
__global__ void matmul_l1_reg(
    const int32_t size_i, const int32_t size_j, const int32_t size_k,
    float const *a,  float const *b, float *c
) {
    // Grid dimensions
    const uint32_t tiles_per_row = size_j / TW;
    const uint32_t tiles_per_col = size_i / TH;

    // Setup the block's SRAM
    extern __shared__ float sram[];
    // Split the SRAM into a double buffer
    constexpr uint32_t a_double_buffer_size = AH * AW;
    constexpr uint32_t b_double_buffer_size = BH * BW;
    float *local_a = sram;
    float *local_a_stage = local_a + a_double_buffer_size;
    float *local_b = local_a_stage + a_double_buffer_size;
    float *local_b_stage = local_b + b_double_buffer_size;

    // Iterate over tiles
    for (uint32_t idx = blockIdx.x; idx < tiles_per_col * tiles_per_row; idx += gridDim.x) {
        // Tile indices
        // uint32_t tile_i = idx / tiles_per_row; // Row major
        // uint32_t tile_j = idx % tiles_per_row;
        uint32_t tile_j = idx / tiles_per_col; // Col major
        uint32_t tile_i = idx % tiles_per_col;

        // Move buffers
        float const *tile_a = a + tile_i * TH * size_k;
        float const *tile_b = b + tile_j * TW;
        float *tile_c = c + tile_i * TH * size_j + tile_j * TW;

            matmul_l1_reg_tile<TH, TW, AH, AW, BH, BW, CH, CW>(
                size_i, size_j, size_k,
                tile_a, tile_b, tile_c,
                local_a, local_b,
                local_a_stage, local_b_stage
            );
    }
}

void launch_matmul_l1_reg(
    int32_t size_i,
    int32_t size_j,
    int32_t size_k,
    float const *a,
    float const *b,
    float *c) {
    // NOTE: (1) A is ixk (2) B is kxj (3) C is ixj

    // Call the kernel based on the size
    int shmem_size_bytes;
    if (size_k == 3072) {
        // First half of test cases
        switch (size_i) {
            case 3072:
                // i,j,k = 3072,3072,3072
                shmem_size_bytes = (192 * 32 + 32 * 192) * 2 * 4; // Double buffer of floats
                CUDA_CHECK(cudaFuncSetAttribute(matmul_l1_reg<192, 192, 192, 32, 32, 192, 6, 6>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size_bytes));
                matmul_l1_reg<192, 192, 192, 32, 32, 192, 6, 6><<<48, 32 * 32, shmem_size_bytes>>>(size_i, size_j, size_k, a, b, c);
                break;
            case 512:
                // i,j,k = 512,3072,3072
                shmem_size_bytes = (128 * 32 + 32 * 128) * 2 * 4;
                CUDA_CHECK(cudaFuncSetAttribute(matmul_l1_reg<128, 128, 128, 32, 32, 128, 4, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size_bytes));
                matmul_l1_reg<128, 128, 128, 32, 32, 128, 4, 4><<<48, 32 * 32, shmem_size_bytes>>>(size_i, size_j, size_k, a, b, c);
                break;
            case 256:
                // i,j,k = 256,3072,3072
                shmem_size_bytes = (128 * 32 + 32 * 128) * 2 * 4;
                CUDA_CHECK(cudaFuncSetAttribute(matmul_l1_reg<128, 128, 128, 32, 32, 128, 4, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size_bytes));
                matmul_l1_reg<128, 128, 128, 32, 32, 128, 4, 4><<<48, 32 * 32, shmem_size_bytes>>>(size_i, size_j, size_k, a, b, c);
                break;
            case 128:
                // i,j,k = 128,3072,3072
                shmem_size_bytes = (64 * 32 + 32 * 64) * 2 * 4;
                CUDA_CHECK(cudaFuncSetAttribute(matmul_l1_reg<64, 64, 64, 32, 32, 64, 2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size_bytes));
                matmul_l1_reg<64, 64, 64, 32, 32, 64, 2, 2><<<48, 32 * 32, shmem_size_bytes>>>(size_i, size_j, size_k, a, b, c);
                break;
            case 64:
                // i,j,k = 64,3072,3072
                shmem_size_bytes = (64 * 32 + 32 * 64) * 2 * 4;
                CUDA_CHECK(cudaFuncSetAttribute(matmul_l1_reg<64, 64, 64, 32, 32, 64, 2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size_bytes));
                matmul_l1_reg<64, 64, 64, 32, 32, 64, 2, 2><<<48, 32 * 32, shmem_size_bytes>>>(size_i, size_j, size_k, a, b, c);
                break;
            case 32:
                // i,j,k = 32,3072,3072
                shmem_size_bytes = (32 * 32 + 32 * 32) * 2 * 4;
                CUDA_CHECK(cudaFuncSetAttribute(matmul_l1_reg<32, 32, 32, 32, 32, 32, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size_bytes));
                matmul_l1_reg<32, 32, 32, 32, 32, 32, 1, 1><<<48, 32 * 32, shmem_size_bytes>>>(size_i, size_j, size_k, a, b, c);
                break;
            case 16:
                // i,j,k = 16,3072,3072
                shmem_size_bytes = (16 * 32 + 32 * 64) * 2 * 4;
                CUDA_CHECK(cudaFuncSetAttribute(matmul_l1_reg<16, 64, 16, 32, 32, 64, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size_bytes));
                matmul_l1_reg<16, 64, 16, 32, 32, 64, 1, 1><<<48, 32 * 32, shmem_size_bytes>>>(size_i, size_j, size_k, a, b, c);
                break;
            case 1:
                // i,j,k = 1,3072,3072
                shmem_size_bytes = (1 * 32 + 32 * 64) * 2 * 4;
                CUDA_CHECK(cudaFuncSetAttribute(matmul_l1_reg<1, 64, 1, 32, 32, 64, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size_bytes));
                matmul_l1_reg<1, 64, 1, 32, 32, 64, 1, 1><<<48, 2 * 32, shmem_size_bytes>>>(size_i, size_j, size_k, a, b, c);
                break;
            default:
                break;
        }
    } else {
        // Second half of test cases
        switch (size_k) {
            case 256:
                // i,j,k = 256,256,256
                shmem_size_bytes = (32 * 32 + 32 * 32) * 2 * 4;
                CUDA_CHECK(cudaFuncSetAttribute(matmul_l1_reg<32, 32, 32, 32, 32, 32, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size_bytes));
                matmul_l1_reg<32, 32, 32, 32, 32, 32, 1, 1><<<48, 32 * 32, shmem_size_bytes>>>(size_i, size_j, size_k, a, b, c);
                break;
            case 1024:
                // i,j,k = 256,256,1024
                shmem_size_bytes = (32 * 32 + 32 * 32) * 2 * 4;
                CUDA_CHECK(cudaFuncSetAttribute(matmul_l1_reg<32, 32, 32, 32, 32, 32, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size_bytes));
                matmul_l1_reg<32, 32, 32, 32, 32, 32, 1, 1><<<48, 32 * 32, shmem_size_bytes>>>(size_i, size_j, size_k, a, b, c);
                break;
            case 8192:
                // i,j,k = 256,256,8192
                shmem_size_bytes = (32 * 32 + 32 * 32) * 2 * 4;
                CUDA_CHECK(cudaFuncSetAttribute(matmul_l1_reg<32, 32, 32, 32, 32, 32, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size_bytes));
                matmul_l1_reg<32, 32, 32, 32, 32, 32, 1, 1><<<48, 32 * 32, shmem_size_bytes>>>(size_i, size_j, size_k, a, b, c);
                break;
            case 32768:
                // i,j,k = 128,128,32768
                shmem_size_bytes = (32 * 32 + 32 * 32) * 2 * 4;
                CUDA_CHECK(cudaFuncSetAttribute(matmul_l1_reg<32, 32, 32, 32, 32, 32, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size_bytes));
                matmul_l1_reg<32, 32, 32, 32, 32, 32, 1, 1><<<48, 32 * 32, shmem_size_bytes>>>(size_i, size_j, size_k, a, b, c);
                break;
            default:
                break;
        }
    }
}

}; // namespace matmul_l1_reg

////////////////////////////////////////////////////////////////////////////////
// Optimized GPU Implementation

namespace matmul_improved {

template <uint32_t tile_height, uint32_t tile_width, uint32_t subtile_size, uint32_t smem_subtile_size>
__device__ void matmul_tile(
    const uint32_t size_i, const uint32_t size_j, const uint32_t size_k, // Matrix dimensions
    float const *a, float const *b, float *c, // Matrices in GMEM
    float *local_a, float *local_b, float *local_a_stage, float *local_b_stage // Matrices in SMEM
) {
    // Each thread gets a c_ik block
    const uint32_t start_i = (threadIdx.x / (tile_width / subtile_size)) * subtile_size;
    const uint32_t start_k = (threadIdx.x % (tile_width / subtile_size)) * subtile_size;

    // Keep c_ik's in local registers
    float local_c_ik[subtile_size * subtile_size] = {0.0f};

    // Load compute buffer
    load_buffer(a, size_j, local_a, smem_subtile_size, tile_height * smem_subtile_size);
    load_buffer(b, size_k, local_b, tile_width, smem_subtile_size * tile_width);

    // local_a transpose tmp buffer
    constexpr uint32_t transpose_size = tile_height * smem_subtile_size / 256; // TODO: Don't hardcode # threads
    float tmp[transpose_size];
    float4 *tmp4 = reinterpret_cast<float4*>(tmp);

    // Iterate over local buffers
    for (uint32_t idx = 0; idx < size_j / smem_subtile_size - 1; ++idx) {
        // Move global buffers
        a += smem_subtile_size;
        b += smem_subtile_size * size_k;

        // Load stage buffer
        load_buffer_async(a, size_j, local_a_stage, smem_subtile_size, tile_height * smem_subtile_size);
        load_buffer_async(b, size_k, local_b_stage, tile_width, smem_subtile_size * tile_width);

        // Transpose local_a
        transpose_buffer(local_a, smem_subtile_size, tile_height * smem_subtile_size, tmp4);

        // Iterate over a_i, b_k
        #pragma unroll
        for (uint32_t j = 0; j < smem_subtile_size; ++j) {
            const uint32_t b_j_offset = j * tile_width + start_k;
            #pragma unroll
            for (uint32_t k = 0; k < subtile_size; ++k) {
                const float tmp = local_b[b_j_offset + k];
                const uint32_t a_i_offset = j * (tile_height + 1) + start_i;
                #pragma unroll
                for (uint32_t i = 0; i < subtile_size; ++i) {
                    local_c_ik[i * subtile_size + k] += local_a[a_i_offset + i] * tmp;
                }
            }
        }

        // Swap double buffers
        __syncthreads();
        __pipeline_wait_prior(0);
        std::swap(local_a, local_a_stage);
        std::swap(local_b, local_b_stage);
    }
    // Process last block
    transpose_buffer(local_a, smem_subtile_size, tile_height * smem_subtile_size, tmp4);
    #pragma unroll
    for (uint32_t j = 0; j < smem_subtile_size; ++j) {
        const uint32_t b_j_offset = j * tile_width + start_k;
        #pragma unroll
        for (uint32_t k = 0; k < subtile_size; ++k) {
            const float tmp = local_b[b_j_offset + k];
            const uint32_t a_i_offset = j * (tile_height + 1) + start_i;
            #pragma unroll
            for (uint32_t i = 0; i < subtile_size; ++i) {
                local_c_ik[i * subtile_size + k] += local_a[a_i_offset + i] * tmp;
            }
        }
    }

    // Write back to main memory at the end
    #pragma unroll
    for (uint32_t c_ik_idx = 0; c_ik_idx < subtile_size * subtile_size; ++c_ik_idx) {
        const uint32_t i = start_i + c_ik_idx / subtile_size;
        const uint32_t k = start_k + c_ik_idx % subtile_size;
        c[i * size_k + k] = local_c_ik[c_ik_idx];
    }
}

template <uint32_t tile_height, uint32_t tile_width, uint32_t subtile_size, uint32_t smem_subtile_size>
__launch_bounds__(256)
__global__ void matmul_improved(
    const int32_t size_i, const int32_t size_j, const int32_t size_k,
    float const *a,  float const *b, float *c
) {
    // Grid dimensions
    const uint32_t tiles_per_row = size_k / tile_width;
    const uint32_t tiles_per_col = size_i / tile_height;

    // Setup the block's SRAM
    extern __shared__ float sram[];
    // Split the SRAM into a double buffer
    constexpr uint32_t a_double_buffer_size = (tile_height + 1) * smem_subtile_size;
    constexpr uint32_t b_double_buffer_size = tile_width * smem_subtile_size;
    float *local_a = sram;
    float *local_a_stage = local_a + a_double_buffer_size;
    float *local_b = local_a_stage + a_double_buffer_size;
    float *local_b_stage = local_b + b_double_buffer_size;

    // Iterate over tiles
    for (uint32_t idx = blockIdx.x; idx < tiles_per_col * tiles_per_row; idx += gridDim.x) {
        // Tile indices
        uint32_t tile_i = idx / tiles_per_row; // Row major
        uint32_t tile_k = idx % tiles_per_row;
        // const uint32_t tile_k = idx / tiles_per_col; // Col major
        // const uint32_t tile_i = idx % tiles_per_col;

        // Move buffers
        float const *tile_a = a + tile_i * tile_height * size_j;
        float const *tile_b = b + tile_k * tile_width;
        float *tile_c = c + tile_i * tile_height * size_k + tile_k * tile_width;

        matmul_tile<tile_height, tile_width, subtile_size, smem_subtile_size>(
            size_i, size_j, size_k,
            tile_a, tile_b, tile_c,
            local_a, local_b,
            local_a_stage, local_b_stage
        );
    }
}

void launch_matmul_improved(
    int32_t size_i,
    int32_t size_j,
    int32_t size_k,
    float const *a,
    float const *b,
    float *c) {
    // // Thread block dimensions
    // constexpr uint32_t num_blocks = 48;
    // constexpr uint32_t num_warps = 8; // Tuning parameter
    // constexpr uint32_t num_threads = 32;

    // // Tile dimensions
    // constexpr uint32_t subtile_size = 8; // Tuning parameter
    // constexpr uint32_t tile_height = num_warps * subtile_size;
    // constexpr uint32_t tile_width = num_threads * subtile_size;

    // // SMEM dimensions
    // constexpr uint32_t smem_subtile_size = 1 * 32; // Tuning parameter
    // // local_a: tile_height x smem_subtile_size
    // // local_b: tile_width x smem_subtile_size
    // constexpr int smem_size_bytes = ((tile_height + 1) + tile_width) * smem_subtile_size * 2 * sizeof(float); // 2 float buffers each

    // // Should we have separate kernels for diff matrix sizes? The tile size above won't utilize all SMs for small matrices
    // CUDA_CHECK(cudaFuncSetAttribute(matmul_improved<tile_height, tile_width, subtile_size, smem_subtile_size>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size_bytes));
    // matmul_improved<tile_height, tile_width, subtile_size, smem_subtile_size><<<num_blocks, num_warps * num_threads, smem_size_bytes>>>(size_i, size_j, size_k, a, b, c);
}

}; // namespace matmul_improved

////////////////////////////////////////////////////////////////////////////////
// Optimized GPU Implementation with Reduction along k

namespace matmul_improved_reduce {

/* TODO: your GPU kernels here... */

size_t get_workspace_size(int32_t size_i, int32_t size_j, int32_t size_k) {
    /* TODO: your CPU code here */
    return 0;
}

void launch_matmul_improved_reduce(
    int32_t size_i,
    int32_t size_j,
    int32_t size_k,
    float const *a, /* pointer to GPU memory */
    float const *b, /* pointer to GPU memory */
    float *c,       /* pointer to GPU memory */
    void *workspace /* pointer to GPU memory */
) {
    /* TODO: your CPU code here */
}

}; // namespace matmul_improved_reduce

/// <--- /your code here --->

////////////////////////////////////////////////////////////////////////////////
///          YOU DO NOT NEED TO MODIFY THE CODE BELOW HERE.                  ///
////////////////////////////////////////////////////////////////////////////////

std::vector<float> read_data(std::string const &path, int32_t size) {
    std::ifstream file(path, std::ios::binary);
    std::vector<float> data(size);
    file.read(reinterpret_cast<char *>(data.data()), data.size() * sizeof(float));
    if (file.fail()) {
        std::cerr << "Failed to read " << path << std::endl;
        std::abort();
    }
    return data;
}

template <typename Reset, typename F>
double
benchmark_ms(double target_time_ms, int32_t num_iters_inner, Reset &&reset, F &&f) {
    double best_time_ms = std::numeric_limits<double>::infinity();
    double elapsed_ms = 0.0;
    while (elapsed_ms < target_time_ms) {
        reset();
        CUDA_CHECK(cudaDeviceSynchronize());
        auto start = std::chrono::high_resolution_clock::now();
        for (int32_t i = 0; i < num_iters_inner; ++i) {
            f();
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto end = std::chrono::high_resolution_clock::now();
        double this_ms = std::chrono::duration<double, std::milli>(end - start).count();
        elapsed_ms += this_ms;
        best_time_ms = std::min(best_time_ms, this_ms / num_iters_inner);
    }
    return best_time_ms;
}

struct BenchmarkConfig {
    int32_t size_i;
    int32_t size_j;
    int32_t size_k;
};

struct TestData {
    std::map<std::tuple<int32_t, int32_t>, std::vector<float>> a;
    std::map<std::tuple<int32_t, int32_t>, std::vector<float>> b;
    std::map<std::tuple<int32_t, int32_t, int32_t>, std::vector<float>> c;
};

TestData read_test_data(
    std::string const &test_data_dir,
    std::vector<BenchmarkConfig> const &configs) {
    auto data = TestData{};
    for (auto const &config : configs) {
        auto size_i = config.size_i;
        auto size_j = config.size_j;
        auto size_k = config.size_k;

        auto path_prefix = test_data_dir + "/test_";

        if (data.a.find({size_i, size_k}) == data.a.end()) {
            data.a[{size_i, size_k}] = read_data(
                path_prefix + "a_" + std::to_string(size_i) + "x" +
                    std::to_string(size_k) + ".bin",
                size_i * size_k);
        }

        if (data.b.find({size_k, size_j}) == data.b.end()) {
            data.b[{size_k, size_j}] = read_data(
                path_prefix + "b_" + std::to_string(size_k) + "x" +
                    std::to_string(size_j) + ".bin",
                size_k * size_j);
        }

        if (data.c.find({size_i, size_j, size_k}) == data.c.end()) {
            data.c[{size_i, size_j, size_k}] = read_data(
                path_prefix + "c_" + std::to_string(size_i) + "x" +
                    std::to_string(size_j) + "x" + std::to_string(size_k) + ".bin",
                size_i * size_j);
        }
    }
    return data;
}

struct BenchmarkResults {
    char const *name;
    std::map<std::tuple<int32_t, int32_t, int32_t>, double> elapsed_ms;
};

enum class Phase {
    WARMUP,
    BENCHMARK,
};

template <typename Impl>
void run_config(
    Phase phase,
    TestData const &data,
    BenchmarkConfig const &config,
    BenchmarkResults &results) {
    auto size_i = config.size_i;
    auto size_j = config.size_j;
    auto size_k = config.size_k;

    auto const &a = data.a.at({size_i, size_k});
    auto const &b = data.b.at({size_k, size_j});
    auto const &c = data.c.at({size_i, size_j, size_k});

    float *a_gpu;
    float *b_gpu;
    float *c_gpu;
    CUDA_CHECK(cudaMalloc(&a_gpu, size_i * size_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&b_gpu, size_k * size_j * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c_gpu, size_i * size_j * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        a_gpu,
        a.data(),
        size_i * size_k * sizeof(float),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        b_gpu,
        b.data(),
        size_k * size_j * sizeof(float),
        cudaMemcpyHostToDevice));

    size_t workspace_size = Impl::get_workspace_size(size_i, size_j, size_k);
    void *workspace_gpu = nullptr;
    if (workspace_size > 0) {
        CUDA_CHECK(cudaMalloc(&workspace_gpu, workspace_size));
        CUDA_CHECK(cudaMemset(workspace_gpu, 0, workspace_size));
    }

    void *flush_gpu = nullptr;
    CUDA_CHECK(cudaMalloc(&flush_gpu, 1024*1024*64));
    CUDA_CHECK(cudaMemset(flush_gpu, 1, 1024*1024*64));

    if (phase == Phase::BENCHMARK) {
        printf("  %6d  %6d  %6d", size_i, size_j, size_k);
    } else {
        printf("  warmup %6d  %6d  %6d", size_i, size_j, size_k);
    }

    Impl::run(size_i, size_j, size_k, a_gpu, b_gpu, c_gpu, workspace_gpu);

    std::vector<float> c_out_host(size_i * size_j);
    CUDA_CHECK(cudaMemcpy(
        c_out_host.data(),
        c_gpu,
        size_i * size_j * sizeof(float),
        cudaMemcpyDeviceToHost));

    double mse = 0.0;
    double ref_mean_square = 0.0;
    for (int32_t i = 0; i < size_i; ++i) {
        for (int32_t j = 0; j < size_j; ++j) {
            float diff = c_out_host[i * size_j + j] - c[i * size_j + j];
            mse += diff * diff;
            ref_mean_square += c[i * size_j + j] * c[i * size_j + j];
        }
    }
    mse /= size_i * size_j;
    ref_mean_square /= size_i * size_j;
    float rmse = std::sqrt(mse);
    float rel_rmse = rmse / std::sqrt(ref_mean_square);

    if (phase == Phase::BENCHMARK) {
        printf("  %8.02e", rel_rmse);
    }

    if (rel_rmse > 1e-5) {
        if (phase == Phase::BENCHMARK) {
            printf("  %9s  %7s", "-", "-");
        }
    } else {
        double target_time_ms = 40.0;
        double elapsed_ms = 0.0;
        if (phase == Phase::BENCHMARK) {
            elapsed_ms = benchmark_ms(
                target_time_ms,
                1,
                [&]() {
                    if (workspace_size > 0) {
                        CUDA_CHECK(cudaMemset(workspace_gpu, 0, workspace_size));
                    }
                    CUDA_CHECK(cudaMemset(flush_gpu, 1, 1024*1024*64));
                },
                [&]() {
                    Impl::run(size_i, size_j, size_k, a_gpu, b_gpu, c_gpu, workspace_gpu);
                });
        } else {
            elapsed_ms = benchmark_ms(
                target_time_ms,
                1,
                [&]() {
                    if (workspace_size > 0) {
                        CUDA_CHECK(cudaMemset(workspace_gpu, 0, workspace_size));
                    }
                    CUDA_CHECK(cudaMemset(flush_gpu, 1, 1024*1024*64));
                },
                [&]() {
                    Impl::run(size_i, size_j, size_k, a_gpu, b_gpu, c_gpu, workspace_gpu);
                }); 
        }

        if (phase == Phase::BENCHMARK) {
            double tflop = 2.0 * size_i * size_k * size_j * 1e-12;
            printf("  %9.02f  %7.02f", elapsed_ms, tflop / (elapsed_ms * 1e-3));

            results.elapsed_ms[{size_i, size_j, size_k}] = elapsed_ms;
        }
    }

    printf("\n");

    CUDA_CHECK(cudaFree(a_gpu));
    CUDA_CHECK(cudaFree(b_gpu));
    CUDA_CHECK(cudaFree(c_gpu));
    CUDA_CHECK(cudaFree(flush_gpu));
    if (workspace_size > 0) {
        CUDA_CHECK(cudaFree(workspace_gpu));
    }
}

template <typename Impl>
BenchmarkResults run_all_configs(
    Phase phase,
    TestData const &data,
    std::vector<BenchmarkConfig> const &configs) {
    auto results = BenchmarkResults{Impl::name};
    if (phase == Phase::WARMUP) {
        printf("warmup %s:\n\n", Impl::name);
    } else {
        printf("%s:\n\n", Impl::name);
        printf(
            "  %-6s  %-6s  %-6s  %-8s  %-9s  %-7s\n",
            "size_i",
            "size_j",
            "size_k",
            "RRMSE",
            "time (ms)",
            "TFLOP/s");
        printf(
            "  %-6s  %-6s  %-6s  %-8s  %-9s  %-7s\n",
            "------",
            "------",
            "------",
            "--------",
            "---------",
            "-------");
    }
    for (auto const &config : configs) {
        run_config<Impl>(phase, data, config, results);
    }
    printf("\n");
    return results;
}

#ifdef HAS_LAB_4_BASELINE_IMPL

struct MatmulL1Reg {
    constexpr static char const *name = "matmul_l1_reg";

    static size_t get_workspace_size(int32_t size_i, int32_t size_j, int32_t size_k) {
        return 0;
    }

    static void
    run(int32_t size_i,
        int32_t size_j,
        int32_t size_k,
        float const *a,
        float const *b,
        float *c,
        void *workspace) {
        matmul_l1_reg::launch_matmul_l1_reg(size_i, size_j, size_k, a, b, c);
    }
};

#endif

struct MatmulImproved {
    constexpr static char const *name = "matmul_improved";

    static size_t get_workspace_size(int32_t size_i, int32_t size_j, int32_t size_k) {
        return 0;
    }

    static void
    run(int32_t size_i,
        int32_t size_j,
        int32_t size_k,
        float const *a,
        float const *b,
        float *c,
        void *workspace) {
        matmul_improved::launch_matmul_improved(size_i, size_j, size_k, a, b, c);
    }
};

struct MatmulImprovedReduce {
    constexpr static char const *name = "matmul_improved_reduce";

    static size_t get_workspace_size(int32_t size_i, int32_t size_j, int32_t size_k) {
        return matmul_improved_reduce::get_workspace_size(size_i, size_j, size_k);
    }

    static void
    run(int32_t size_i,
        int32_t size_j,
        int32_t size_k,
        float const *a,
        float const *b,
        float *c,
        void *workspace) {
        matmul_improved_reduce::launch_matmul_improved_reduce(
            size_i,
            size_j,
            size_k,
            a,
            b,
            c,
            workspace);
    }
};

std::vector<BenchmarkResults> run_all_impls(
    Phase phase,
    TestData const &data,
    std::vector<BenchmarkConfig> const &configs) {
    auto results = std::vector<BenchmarkResults>{};
#ifdef HAS_LAB_4_BASELINE_IMPL
    results.push_back(run_all_configs<MatmulL1Reg>(phase, data, configs));
#endif
    results.push_back(run_all_configs<MatmulImproved>(phase, data, configs));
    results.push_back(run_all_configs<MatmulImprovedReduce>(phase, data, configs));
    return results;
}

void write_json_results(
    std::string const &path,
    std::vector<BenchmarkResults> const &results) {
    auto file = std::ofstream(path);
    file << "{\n";
    for (int32_t i = 0; i < results.size(); ++i) {
        auto const &result = results.at(i);
        file << "  \"" << result.name << "\": [\n";
        int32_t j = 0;
        for (auto const &[config, elapsed_ms] : result.elapsed_ms) {
            auto [size_i, size_j, size_k] = config;
            double tflop = 2.0 * size_i * size_k * size_j * 1e-12;
            double tflop_per_sec = tflop / (elapsed_ms * 1e-3);
            file << "    {\n";
            file << "      \"size_i\": " << size_i << ",\n";
            file << "      \"size_j\": " << size_j << ",\n";
            file << "      \"size_k\": " << size_k << ",\n";
            file << "      \"elapsed_ms\": " << elapsed_ms << ",\n";
            file << "      \"tflop_per_sec\": " << tflop_per_sec << "\n";
            file << "    }";
            if (j + 1 < result.elapsed_ms.size()) {
                file << ",";
            }
            file << "\n";
            ++j;
        }
        file << "  ]";
        if (i + 1 < results.size()) {
            file << ",";
        }
        file << "\n";
    }
    file << "}\n";
}

int main(int argc, char **argv) {
    std::string test_data_dir = ".";


    auto configs = std::vector<BenchmarkConfig>{
        {3072, 3072, 3072},
        {512, 3072, 3072},
        {256, 3072, 3072},
        {128, 3072, 3072},
        {64, 3072, 3072},
        {32, 3072, 3072},
        {16, 3072, 3072},
        {1, 3072, 3072},
        {256, 256, 256},
        {256, 256, 1024},
        {256, 256, 8192},
        {128, 128, 32768},
    };
    auto data = read_test_data(test_data_dir, configs);
    run_all_impls(Phase::WARMUP, data, configs);
    auto results = run_all_impls(Phase::BENCHMARK, data, configs);

    for (int32_t j = 1; j < results.size(); ++j) {
        for (int32_t i = j; i > 0;) {
            --i;
            auto const &first = results.at(i);
            auto const &second = results.at(j);
            printf("\nspeedups %s -> %s:\n\n", first.name, second.name);
            printf("  %-6s  %-6s  %-6s  %-7s\n", "size_i", "size_j", "size_k", "speedup");
            printf("  %-6s  %-6s  %-6s  %-7s\n", "------", "------", "------", "-------");
            for (auto const &config : configs) {
                auto size_i = config.size_i;
                auto size_j = config.size_j;
                auto size_k = config.size_k;
                printf("  %6d  %6d  %6d", size_i, size_j, size_k);
                auto it_first = first.elapsed_ms.find({size_i, size_j, size_k});
                auto it_second = second.elapsed_ms.find({size_i, size_j, size_k});
                if (it_first != first.elapsed_ms.end() &&
                    it_second != second.elapsed_ms.end()) {
                    printf("  %6.02fx", it_first->second / it_second->second);
                } else {
                    printf("  %7s", "-");
                }
                printf("\n");
            }
        }
    }

    write_json_results("out/results.json", results);

    return 0;
}
