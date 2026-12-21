/**
 * Fused CUDA kernels for Crane transformer inference.
 *
 * Targets: sm_80+ (Ampere & newer, bf16 support)
 *
 * Kernels:
 *   1. fused_rmsnorm_residual_bf16  — RMSNorm + residual save
 *   2. fused_silu_mul_bf16          — SiLU(gate) * up  (one pass)
 *   3. fused_add_rmsnorm_bf16       — residual_add + RMSNorm (one pass)
 *   4. gpu_argmax_bf16              — GPU-side argmax over vocab (greedy decode)
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

// =====================================================================
// Helpers
// =====================================================================

static constexpr int WARP_SIZE = 32;

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max_f32(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

// Fast SiLU: x * sigmoid(x) = x / (1 + exp(-x))
__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

// =====================================================================
// 1. Fused RMSNorm — one block per row
//
//    dst[row, col] = (x[row, col] / rms) * weight[col]
//    where rms = sqrt(mean(x²) + eps)
//
//    Identical to candle's rmsnorm but with explicit bf16 I/O and
//    handles up to 16384 columns per warp-tree reduction.
// =====================================================================

extern "C" __global__ void fused_rmsnorm_bf16(
    const __nv_bfloat16 *__restrict__ x,      // [rows, cols]
    __nv_bfloat16       *__restrict__ dst,     // [rows, cols]
    const __nv_bfloat16 *__restrict__ weight,  // [cols]
    const int ncols,
    const float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;

    // Phase 1: compute sum of squares
    float sum_sq = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        float v = __bfloat162float(x[row * ncols + col]);
        sum_sq += v * v;
    }

    // Warp reduce
    sum_sq = warp_reduce_sum_f32(sum_sq);

    // Cross-warp reduce via shared memory
    __shared__ float s_partial[32];
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;
    int num_warps = block_size / WARP_SIZE;

    if (lane_id == 0) s_partial[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        sum_sq = (lane_id < num_warps) ? s_partial[lane_id] : 0.0f;
        sum_sq = warp_reduce_sum_f32(sum_sq);
        if (lane_id == 0) s_partial[0] = sum_sq;
    }
    __syncthreads();

    float scale = rsqrtf(s_partial[0] / (float)ncols + eps);

    // Phase 2: normalize and write output
    for (int col = tid; col < ncols; col += block_size) {
        float v = __bfloat162float(x[row * ncols + col]);
        float w = __bfloat162float(weight[col]);
        dst[row * ncols + col] = __float2bfloat16(v * scale * w);
    }
}

// =====================================================================
// 2. Fused SiLU(gate) * up — one pass over 2 * intermediate_size
//
//    Input:  gate_up [rows, 2*intermediate_size]  (gate||up concatenated)
//    Output: dst     [rows, intermediate_size]
//    dst[i] = silu(gate_up[i]) * gate_up[i + intermediate_size]
//
//    Saves 2 kernel launches (separate silu + mul) and 1 intermediate
//    tensor allocation.
// =====================================================================

extern "C" __global__ void fused_silu_mul_bf16(
    const __nv_bfloat16 *__restrict__ gate_up,  // [rows, 2*intermediate_size]
    __nv_bfloat16       *__restrict__ dst,       // [rows, intermediate_size]
    const int intermediate_size
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;

    const __nv_bfloat16 *gate_row = gate_up + row * 2 * intermediate_size;
    const __nv_bfloat16 *up_row   = gate_row + intermediate_size;
    __nv_bfloat16       *dst_row  = dst + row * intermediate_size;

    for (int i = tid; i < intermediate_size; i += block_size) {
        float g = __bfloat162float(gate_row[i]);
        float u = __bfloat162float(up_row[i]);
        dst_row[i] = __float2bfloat16(fast_silu(g) * u);
    }
}

// f16 variant
extern "C" __global__ void fused_silu_mul_f16(
    const __half *__restrict__ gate_up,
    __half       *__restrict__ dst,
    const int intermediate_size
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;

    const __half *gate_row = gate_up + row * 2 * intermediate_size;
    const __half *up_row   = gate_row + intermediate_size;
    __half       *dst_row  = dst + row * intermediate_size;

    for (int i = tid; i < intermediate_size; i += block_size) {
        float g = __half2float(gate_row[i]);
        float u = __half2float(up_row[i]);
        dst_row[i] = __float2half(fast_silu(g) * u);
    }
}

// f32 variant
extern "C" __global__ void fused_silu_mul_f32(
    const float *__restrict__ gate_up,
    float       *__restrict__ dst,
    const int intermediate_size
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;

    const float *gate_row = gate_up + row * 2 * intermediate_size;
    const float *up_row   = gate_row + intermediate_size;
    float       *dst_row  = dst + row * intermediate_size;

    for (int i = tid; i < intermediate_size; i += block_size) {
        float g = gate_row[i];
        float u = up_row[i];
        dst_row[i] = fast_silu(g) * u;
    }
}

// =====================================================================
// 3. Fused residual_add + RMSNorm — one read of hidden, write norm + residual
//
//    residual[row] += hidden[row]            (in-place update)
//    dst[row] = rmsnorm(residual[row]) * weight
//
//    Eliminates the separate add kernel + RMSNorm kernel + extra read.
// =====================================================================

extern "C" __global__ void fused_add_rmsnorm_bf16(
    __nv_bfloat16       *__restrict__ residual,  // [rows, cols] — updated in-place
    const __nv_bfloat16 *__restrict__ hidden,    // [rows, cols] — value to add
    __nv_bfloat16       *__restrict__ dst,        // [rows, cols] — normalized output
    const __nv_bfloat16 *__restrict__ weight,     // [cols]
    const int ncols,
    const float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    const int row_offset = row * ncols;

    // Phase 1: add residual, compute sum of squares
    float sum_sq = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        float r = __bfloat162float(residual[row_offset + col]);
        float h = __bfloat162float(hidden[row_offset + col]);
        float v = r + h;
        // Write residual back (in-place update)
        residual[row_offset + col] = __float2bfloat16(v);
        sum_sq += v * v;
    }

    // Warp + cross-warp reduce
    sum_sq = warp_reduce_sum_f32(sum_sq);
    __shared__ float s_partial[32];
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;
    int num_warps = block_size / WARP_SIZE;

    if (lane_id == 0) s_partial[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        sum_sq = (lane_id < num_warps) ? s_partial[lane_id] : 0.0f;
        sum_sq = warp_reduce_sum_f32(sum_sq);
        if (lane_id == 0) s_partial[0] = sum_sq;
    }
    __syncthreads();

    float scale = rsqrtf(s_partial[0] / (float)ncols + eps);

    // Phase 2: normalize from updated residual
    for (int col = tid; col < ncols; col += block_size) {
        float v = __bfloat162float(residual[row_offset + col]);
        float w = __bfloat162float(weight[col]);
        dst[row_offset + col] = __float2bfloat16(v * scale * w);
    }
}

// =====================================================================
// 3b. Fused residual_add + RMSNorm (out-of-place variant)
//
//     sum_out[row] = residual[row] + hidden[row]
//     norm_out[row] = rmsnorm(sum_out[row]) * weight
//
//     Non-mutating: reads residual, writes to separate sum_out buffer.
//     Eliminates separate add kernel + RMSNorm kernel + extra memory read.
// =====================================================================

extern "C" __global__ void fused_add_rmsnorm_out_bf16(
    const __nv_bfloat16 *__restrict__ residual,  // [rows, cols] — read only
    const __nv_bfloat16 *__restrict__ hidden,    // [rows, cols] — read only
    __nv_bfloat16       *__restrict__ sum_out,   // [rows, cols] — residual + hidden
    __nv_bfloat16       *__restrict__ norm_out,  // [rows, cols] — normalized output
    const __nv_bfloat16 *__restrict__ weight,    // [cols]
    const int ncols,
    const float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    const int row_offset = row * ncols;

    // Phase 1: compute sum, write sum_out, accumulate sum of squares
    float sum_sq = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        float r = __bfloat162float(residual[row_offset + col]);
        float h = __bfloat162float(hidden[row_offset + col]);
        float v = r + h;
        sum_out[row_offset + col] = __float2bfloat16(v);
        sum_sq += v * v;
    }

    // Warp + cross-warp reduce
    sum_sq = warp_reduce_sum_f32(sum_sq);
    __shared__ float s_partial[32];
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;
    int num_warps = block_size / WARP_SIZE;

    if (lane_id == 0) s_partial[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        sum_sq = (lane_id < num_warps) ? s_partial[lane_id] : 0.0f;
        sum_sq = warp_reduce_sum_f32(sum_sq);
        if (lane_id == 0) s_partial[0] = sum_sq;
    }
    __syncthreads();

    float scale = rsqrtf(s_partial[0] / (float)ncols + eps);

    // Phase 2: normalize from sum_out (same addresses, L1-hot)
    for (int col = tid; col < ncols; col += block_size) {
        float v = __bfloat162float(sum_out[row_offset + col]);
        float w = __bfloat162float(weight[col]);
        norm_out[row_offset + col] = __float2bfloat16(v * scale * w);
    }
}

// =====================================================================
// 4. GPU Argmax — two-phase reduction for vocab-size vectors
//
//    Phase 1: Each block reduces a chunk of rows → per-block max + argmax
//    Phase 2: Single block reduces per-block results → final argmax
//
//    For greedy decode: replaces 303KB DtoH + CPU argmax with
//    a single scalar (4 bytes) DtoH.
// =====================================================================

extern "C" __global__ void gpu_argmax_bf16_phase1(
    const __nv_bfloat16 *__restrict__ logits,  // [vocab_size]
    float               *__restrict__ block_max_vals,
    int32_t             *__restrict__ block_max_idxs,
    const int vocab_size
) {
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    const int bid = blockIdx.x;
    const int num_blocks = gridDim.x;

    // Each block handles a strided chunk
    int chunk = (vocab_size + num_blocks - 1) / num_blocks;
    int start = bid * chunk;
    int end   = min(start + chunk, vocab_size);

    float local_max = -INFINITY;
    int   local_idx = -1;

    for (int i = start + tid; i < end; i += block_size) {
        float v = __bfloat162float(logits[i]);
        if (v > local_max) {
            local_max = v;
            local_idx = i;
        }
    }

    // Warp reduce
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xffffffff, local_max, offset);
        int   other_idx = __shfl_down_sync(0xffffffff, local_idx, offset);
        if (other_val > local_max) {
            local_max = other_val;
            local_idx = other_idx;
        }
    }

    // Cross-warp reduce
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;
    int num_warps = block_size / WARP_SIZE;

    __shared__ float s_max_vals[32];
    __shared__ int   s_max_idxs[32];

    if (lane_id == 0) {
        s_max_vals[warp_id] = local_max;
        s_max_idxs[warp_id] = local_idx;
    }
    __syncthreads();

    if (warp_id == 0 && lane_id < num_warps) {
        local_max = s_max_vals[lane_id];
        local_idx = s_max_idxs[lane_id];

        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
            float other_val = __shfl_down_sync(0xffffffff, local_max, offset);
            int   other_idx = __shfl_down_sync(0xffffffff, local_idx, offset);
            if (other_val > local_max) {
                local_max = other_val;
                local_idx = other_idx;
            }
        }

        if (lane_id == 0) {
            block_max_vals[bid] = local_max;
            block_max_idxs[bid] = local_idx;
        }
    }
}

extern "C" __global__ void gpu_argmax_phase2(
    const float   *__restrict__ block_max_vals,
    const int32_t *__restrict__ block_max_idxs,
    int32_t       *__restrict__ output_token,
    const int num_blocks
) {
    const int tid = threadIdx.x;

    float best_val = -INFINITY;
    int   best_idx = -1;

    for (int i = tid; i < num_blocks; i += blockDim.x) {
        float v = block_max_vals[i];
        if (v > best_val) {
            best_val = v;
            best_idx = block_max_idxs[i];
        }
    }

    // Warp reduce
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xffffffff, best_val, offset);
        int   other_idx = __shfl_down_sync(0xffffffff, best_idx, offset);
        if (other_val > best_val) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }

    // Cross-warp reduce
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    __shared__ float s_vals[32];
    __shared__ int   s_idxs[32];

    if (lane_id == 0) {
        s_vals[warp_id] = best_val;
        s_idxs[warp_id] = best_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        int num_warps = blockDim.x / WARP_SIZE;
        best_val = (lane_id < num_warps) ? s_vals[lane_id] : -INFINITY;
        best_idx = (lane_id < num_warps) ? s_idxs[lane_id] : -1;

        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
            float other_val = __shfl_down_sync(0xffffffff, best_val, offset);
            int   other_idx = __shfl_down_sync(0xffffffff, best_idx, offset);
            if (other_val > best_val) {
                best_val = other_val;
                best_idx = other_idx;
            }
        }

        if (lane_id == 0) {
            *output_token = best_idx;
        }
    }
}

// =====================================================================
// 5. Fused residual_add in-place: residual += hidden
//    Simple element-wise kernel to avoid candle's tensor add overhead.
// =====================================================================

extern "C" __global__ void fused_residual_add_bf16(
    __nv_bfloat16       *__restrict__ residual,  // [n] — updated in-place
    const __nv_bfloat16 *__restrict__ hidden,    // [n]
    const int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float r = __bfloat162float(residual[idx]);
        float h = __bfloat162float(hidden[idx]);
        residual[idx] = __float2bfloat16(r + h);
    }
}

// =====================================================================
// 6. GPU TopK — two-stage block reduction (k ≤ 64)
//
//    Stage 1: Each block processes `items_per_block` elements from
//             the input, producing per-block top-k.
//    Stage 2: Single block merges all per-block results → final top-k
//             indices output.
// =====================================================================

static inline __device__ void topk_insert(
    float v,
    uint32_t i,
    float * vals,
    uint32_t * idx,
    const int k
) {
    if (v <= vals[k - 1]) return;
    int p = k - 1;
    while (p > 0 && v > vals[p - 1]) {
        vals[p] = vals[p - 1];
        idx[p] = idx[p - 1];
        --p;
    }
    vals[p] = v;
    idx[p] = i;
}

extern "C" __global__ void topk_stage1_f32(
    const float * x,
    const uint32_t n,
    const uint32_t k,
    const uint32_t items_per_block,
    float * out_vals,
    uint32_t * out_idx
) {
    const uint32_t start = blockIdx.x * items_per_block;
    const uint32_t end = min(n, start + items_per_block);
    if (start >= end) return;

    float vals[64];
    uint32_t idx[64];
#pragma unroll
    for (int j = 0; j < 64; ++j) {
        vals[j] = -INFINITY;
        idx[j] = 0;
    }

    for (uint32_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        float v = x[i];
        topk_insert(v, i, vals, idx, (int)k);
    }

    extern __shared__ uint8_t smem[];
    float * block_vals = (float *)smem;
    uint32_t * block_idx = (uint32_t *)(block_vals + (uint32_t)blockDim.x * k);

    const uint32_t base = (uint32_t)threadIdx.x * k;
    for (uint32_t j = 0; j < k; ++j) {
        block_vals[base + j] = vals[j];
        block_idx[base + j] = idx[j];
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        float bvals[64];
        uint32_t bidx[64];
#pragma unroll
        for (int j = 0; j < 64; ++j) {
            bvals[j] = -INFINITY;
            bidx[j] = 0;
        }
        for (uint32_t t = 0; t < (uint32_t)blockDim.x; ++t) {
            const uint32_t tb = t * k;
            for (uint32_t j = 0; j < k; ++j) {
                topk_insert(block_vals[tb + j], block_idx[tb + j], bvals, bidx, (int)k);
            }
        }
        const uint32_t out_base = blockIdx.x * k;
        for (uint32_t j = 0; j < k; ++j) {
            out_vals[out_base + j] = bvals[j];
            out_idx[out_base + j] = bidx[j];
        }
    }
}

extern "C" __global__ void topk_stage2_f32(
    const float * in_vals,
    const uint32_t * in_idx,
    const uint32_t m,
    const uint32_t k,
    uint32_t * out_idx
) {
    float vals[64];
    uint32_t idx[64];
    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        vals[j] = -INFINITY;
        idx[j] = 0;
    }

    for (uint32_t i = threadIdx.x; i < m; i += blockDim.x) {
        float v = in_vals[i];
        uint32_t id = in_idx[i];
        topk_insert(v, id, vals, idx, (int)k);
    }

    extern __shared__ uint8_t smem2[];
    float * block_vals = (float *)smem2;
    uint32_t * block_idx = (uint32_t *)(block_vals + (uint32_t)blockDim.x * k);

    const uint32_t base = (uint32_t)threadIdx.x * k;
    for (uint32_t j = 0; j < k; ++j) {
        block_vals[base + j] = vals[j];
        block_idx[base + j] = idx[j];
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        float bvals[64];
        uint32_t bidx[64];
#pragma unroll
        for (int j = 0; j < 64; ++j) {
            bvals[j] = -INFINITY;
            bidx[j] = 0;
        }
        for (uint32_t t = 0; t < (uint32_t)blockDim.x; ++t) {
            const uint32_t tb = t * k;
            for (uint32_t j = 0; j < k; ++j) {
                topk_insert(block_vals[tb + j], block_idx[tb + j], bvals, bidx, (int)k);
            }
        }
        for (uint32_t j = 0; j < k; ++j) {
            out_idx[j] = bidx[j];
        }
    }
}


// =====================================================================
// Depthwise causal conv1d (kernel_size KS) + SiLU. Replaces the window-stack
// (a per-timestep Tensor::stack of T slices, ~194MB/layer) with one launch.
//   x, out: (B, C, T) contiguous ; w: (C, KS)
//   out[b,c,t] = silu( sum_{k=0..KS-1} x[b,c,t-(KS-1)+k] * w[c,k] )   (t<0 -> 0)
// One thread per output element (grid-stride).
// =====================================================================
extern "C" __global__ void causal_conv1d_silu_bf16(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ w,
    __nv_bfloat16       *__restrict__ out,
    const long total, const int C, const int T, const int KS
) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long)gridDim.x * blockDim.x) {
        const int t = (int)(i % T);
        const int c = (int)((i / T) % C);
        const long base = i - t;                 // b*C*T + c*T
        const __nv_bfloat16 *wc = w + (long)c * KS;
        float acc = 0.f;
        for (int k = 0; k < KS; ++k) {
            int tt = t - (KS - 1) + k;
            if (tt >= 0) acc += __bfloat162float(x[base + tt]) * __bfloat162float(wc[k]);
        }
        out[i] = __float2bfloat16(fast_silu(acc));
    }
}

extern "C" __global__ void causal_conv1d_silu_f32(
    const float *__restrict__ x,
    const float *__restrict__ w,
    float       *__restrict__ out,
    const long total, const int C, const int T, const int KS
) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long)gridDim.x * blockDim.x) {
        const int t = (int)(i % T);
        const int c = (int)((i / T) % C);
        const long base = i - t;
        const float *wc = w + (long)c * KS;
        float acc = 0.f;
        for (int k = 0; k < KS; ++k) {
            int tt = t - (KS - 1) + k;
            if (tt >= 0) acc += x[base + tt] * wc[k];
        }
        out[i] = fast_silu(acc);
    }
}

// =====================================================================
// Chunked delta-rule intra-chunk inverse (forward substitution).
// Replaces a 63-step Python-style loop of full-tensor slice_assigns.
// Input a (G,C,C) strictly-lower; output (G,C,C) = substituted + identity.
// One block per group, C threads (one per column), shared C*C tile.
//   for i in 1..C: row_i[j] = a[i,j] + sum_{k<i} a_orig[i,k]*T[k,j]   (j<i)
//   then T += I
// =====================================================================
extern "C" __global__ void chunk_delta_invert_f32(
    const float *__restrict__ a, float *__restrict__ out, const int C
) {
    extern __shared__ float tile[];   // C*C
    __shared__ float row_orig[128];   // C <= 128
    const int g = blockIdx.x;
    const int j = threadIdx.x;        // column
    const float *ag = a + (long)g * C * C;
    float *og = out + (long)g * C * C;
    for (int r = 0; r < C; ++r) tile[r * C + j] = ag[r * C + j];
    __syncthreads();
    for (int i = 1; i < C; ++i) {
        if (j < i) row_orig[j] = tile[i * C + j];
        __syncthreads();
        if (j < i) {
            float acc = row_orig[j];
            for (int k = 0; k < i; ++k) acc += row_orig[k] * tile[k * C + j];
            tile[i * C + j] = acc;
        }
        __syncthreads();
    }
    for (int r = 0; r < C; ++r)
        og[r * C + j] = tile[r * C + j] + (r == j ? 1.0f : 0.0f);
}

// =====================================================================
// Chunked delta-rule intra-chunk inverse (repeated squaring).
// `a` (G,C,C) is strictly-lower-triangular, hence nilpotent: a^C = 0 exactly.
// So (I-a)^-1 = sum_{k=0}^{C-1} a^k, computed exactly in ceil(log2(C)) doubling
// steps instead of the C-1 sequential forward-substitution steps above:
//   P0 = I + a
//   L_{s+1} = L_s @ L_s                 (L_0 = a)
//   P_{s+1} = P_s + P_s @ L_{s+1}       (extends coverage to a^(2^(s+1)-1))
// After ceil(log2(C)) steps, P covers a^0..a^(C-1) exactly (higher powers are
// zero, so overshooting past C-1 is harmless). Same one-block-per-group shape
// and shared-mem budget as the substitution kernel (2*C*C f32), but only
// ~2*ceil(log2 C) syncthreads instead of ~2*(C-1), and every step is a full
// C-wide parallel matmul instead of a shrinking triangular slice.
// =====================================================================
extern "C" __global__ void chunk_delta_invert_sq_f32(
    const float *__restrict__ a, float *__restrict__ out, const int C
) {
    extern __shared__ float sh[];   // [0..C*C)=L, [C*C..2*C*C)=P
    float *L = sh;
    float *P = sh + C * C;
    const int g = blockIdx.x;
    const int j = threadIdx.x;        // column, one thread per column
    const float *ag = a + (long)g * C * C;
    float *og = out + (long)g * C * C;

    for (int i = 0; i < C; ++i) {
        float v = ag[i * C + j];
        L[i * C + j] = v;
        P[i * C + j] = v + (i == j ? 1.0f : 0.0f);
    }
    __syncthreads();

    int steps = 0;
    for (int n = 1; n < C; n <<= 1) steps++;

    float col[128]; // C <= 128, one thread's output column for this step
    for (int s = 0; s < steps; ++s) {
        // col[i] = (L @ L)[i,j], read entirely from the not-yet-overwritten L.
        for (int i = 0; i < C; ++i) {
            float acc = 0.f;
            for (int k = 0; k < C; ++k) acc += L[i * C + k] * L[k * C + j];
            col[i] = acc;
        }
        __syncthreads(); // all threads done reading old L before we overwrite it
        for (int i = 0; i < C; ++i) L[i * C + j] = col[i];
        __syncthreads(); // new L fully visible before using it against P

        // col[i] = (P + P @ Lnew)[i,j], read old P + fresh L.
        for (int i = 0; i < C; ++i) {
            float acc = P[i * C + j];
            for (int k = 0; k < C; ++k) acc += P[i * C + k] * L[k * C + j];
            col[i] = acc;
        }
        __syncthreads(); // all threads done reading old P before we overwrite it
        for (int i = 0; i < C; ++i) P[i * C + j] = col[i];
        __syncthreads();
    }

    for (int i = 0; i < C; ++i) og[i * C + j] = P[i * C + j];
}

// =====================================================================
// Fused gated RMSNorm: out = rmsnorm(x)*weight * silu(gate).
//   x: (rows, D) f32 ; gate,weight: bf16 ; out: (rows, D) bf16.
// One block per row; block-reduces sum(x^2) over D.
// =====================================================================
extern "C" __global__ void fused_rmsnorm_gated(
    const float *__restrict__ x,
    const __nv_bfloat16 *__restrict__ gate,
    const __nv_bfloat16 *__restrict__ w,
    __nv_bfloat16 *__restrict__ out,
    const int D, const float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int bs = blockDim.x;
    const float *xr = x + (long)row * D;
    const __nv_bfloat16 *gr = gate + (long)row * D;
    __nv_bfloat16 *outr = out + (long)row * D;

    float ss = 0.f;
    for (int d = tid; d < D; d += bs) { float v = xr[d]; ss += v * v; }
    ss = warp_reduce_sum_f32(ss);
    __shared__ float sh[32];
    if ((tid & 31) == 0) sh[tid >> 5] = ss;
    __syncthreads();
    int nwarps = (bs + 31) / 32;
    if (tid < 32) {
        ss = (tid < nwarps) ? sh[tid] : 0.f;
        ss = warp_reduce_sum_f32(ss);
    }
    __shared__ float inv_sh;
    if (tid == 0) inv_sh = rsqrtf(ss / (float)D + eps);
    __syncthreads();
    const float inv = inv_sh;

    for (int d = tid; d < D; d += bs) {
        float xn = xr[d] * inv * __bfloat162float(w[d]);
        outr[d] = __float2bfloat16(xn * fast_silu(__bfloat162float(gr[d])));
    }
}

// =====================================================================
// GDN scan glue: chunk decay mask.
//   g_cs: (G,C) within-chunk cumulative log-decay.
//   out : (G,C,C), out[g,i,j] = (i>=j) ? exp(g_cs[g,i] - g_cs[g,j]) : 0.
// Replaces candle's broadcast_sub -> mask -> exp -> mask chain (4 launches +
// a (G,C,C) `diff` intermediate) with one grid-stride pass reading only (G,C).
// =====================================================================
extern "C" __global__ void gdn_decay_mask_f32(
    const float *__restrict__ g_cs, float *__restrict__ out,
    const long total, const int C
) {
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long)gridDim.x * blockDim.x) {
        const int j = (int)(idx % C);
        const int i = (int)((idx / C) % C);
        const long g = idx / ((long)C * C);
        const float *gg = g_cs + g * C;
        out[idx] = (i >= j) ? expf(gg[i] - gg[j]) : 0.0f;
    }
}

// =====================================================================
// GDN scan glue: negated strict-lower masked product.
//   kk, decay: (G,C,C).  out[g,i,j] = (i>j) ? -(kk*decay) : 0.
// Replaces candle's broadcast_mul -> neg -> broadcast_mul (3 launches).
// =====================================================================
extern "C" __global__ void gdn_neg_lower_mul_f32(
    const float *__restrict__ kk, const float *__restrict__ decay,
    float *__restrict__ out, const long total, const int C
) {
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long)gridDim.x * blockDim.x) {
        const int j = (int)(idx % C);
        const int i = (int)((idx / C) % C);
        out[idx] = (i > j) ? -(kk[idx] * decay[idx]) : 0.0f;
    }
}

// =====================================================================
// Fused chunked delta-rule cross-chunk recurrence — tiled, shared-memory state.
// One block per (group g, column tile of width W=32). The tile's state (Hk x W)
// and v_new (C x W) live in shared memory; blockDim=256 = P(8) partitions x W(32)
// columns. Output column e is independent (no cross-thread reduction on outputs);
// partitions split the a/d loops for parallelism. Grid = BH * (Hv/W).
//   attn_all (BH,Nc,C,C), qg_all/kcd_all/ks_all (BH,Nc,C,Hk),
//   v_all (BH,Nc,C,Hv), glast_exp (BH,Nc)  ->  core_all (BH,Nc,C,Hv)
//   Hk<=128, C<=64, Hv % 32 == 0.
// =====================================================================
extern "C" __global__ void fused_chunk_recurrence_f32(
    const float *__restrict__ attn_all,
    const float *__restrict__ qg_all,
    const float *__restrict__ kcd_all,
    const float *__restrict__ ks_all,
    const float *__restrict__ v_all,
    const float *__restrict__ glast_exp,
    float *__restrict__ core_all,
    const int BH, const int Nc, const int C, const int Hk, const int Hv
) {
    const int W = 32;
    const int P = blockDim.x / W;      // partitions
    const int e = threadIdx.x % W;     // local column
    const int p = threadIdx.x / W;     // partition
    const int tiles = Hv / W;
    const int g = blockIdx.x / tiles;
    const int col0 = (blockIdx.x % tiles) * W;
    const int ge = col0 + e;           // global column

    extern __shared__ float sh[];
    float *state = sh;                 // [Hk*W]
    float *vnew = sh + Hk * W;         // [C*W]

    for (int d = p; d < Hk; d += P) state[d * W + e] = 0.f;
    __syncthreads();

    for (int i = 0; i < Nc; ++i) {
        const long chunk = (long)g * Nc + i;
        const float *attn_c = attn_all + chunk * C * C;
        const float *qg_c = qg_all + chunk * C * Hk;
        const float *kcd_c = kcd_all + chunk * C * Hk;
        const float *ks_c = ks_all + chunk * C * Hk;
        const float *v_c = v_all + chunk * C * Hv;
        float *core_c = core_all + chunk * C * Hv;

        // v_new[a][e] = v[a][ge] - sum_d kcd[a][d]*state[d][e]   (a over partitions)
        for (int a = p; a < C; a += P) {
            const float *kcd_a = kcd_c + a * Hk;
            float acc = 0.f;
            for (int d = 0; d < Hk; ++d) acc += kcd_a[d] * state[d * W + e];
            vnew[a * W + e] = v_c[a * Hv + ge] - acc;
        }
        __syncthreads();

        // core[a][ge] = sum_d qg[a][d]*state[d][e] + sum_b attn[a][b]*vnew[b][e]
        for (int a = p; a < C; a += P) {
            const float *qg_a = qg_c + a * Hk;
            float ai = 0.f;
            for (int d = 0; d < Hk; ++d) ai += qg_a[d] * state[d * W + e];
            const float *attn_a = attn_c + a * C;
            float cc = ai;
            for (int b = 0; b < C; ++b) cc += attn_a[b] * vnew[b * W + e];
            core_c[a * Hv + ge] = cc;
        }
        __syncthreads(); // finish reading state before the update below overwrites it

        // state[d][e] = state[d][e]*g_last + sum_a ks[a][d]*vnew[a][e]  (d over partitions)
        const float gl = glast_exp[chunk];
        for (int d = p; d < Hk; d += P) {
            float kv = 0.f;
            for (int a = 0; a < C; ++a) kv += ks_c[a * Hk + d] * vnew[a * W + e];
            state[d * W + e] = state[d * W + e] * gl + kv;
        }
        __syncthreads();
    }
}

// =====================================================================
// FP8 W8A8 quantization: bf16 -> E4M3 with a scalar reciprocal scale.
//   y[i] = (__nv_fp8_e4m3)( bf16_to_f32(x[i]) * inv )   where inv = 448/absmax.
// Used to quantize both activations (per-forward) and weights (offline).
// =====================================================================
extern "C" __global__ void quant_e4m3_bf16(
    const __nv_bfloat16 *__restrict__ x, __nv_fp8_e4m3 *__restrict__ y,
    const float inv, const long n
) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long)gridDim.x * blockDim.x) {
        y[i] = (__nv_fp8_e4m3)(__bfloat162float(x[i]) * inv);
    }
}

// =====================================================================
// FP8 activation quant, fully on-device (no host sync): compute per-tensor
// absmax over bf16 x, then quantize to E4M3 and emit the activation scale.
// =====================================================================
extern "C" __global__ void set_zero_f32(float *p) {
    if (blockIdx.x == 0 && threadIdx.x == 0) p[0] = 0.0f;
}

__device__ __forceinline__ void atomic_max_f32(float *addr, float val) {
    // Valid for non-negative values: int ordering matches float ordering.
    int *ia = (int *)addr;
    int old = *ia, assumed;
    do {
        assumed = old;
        old = atomicCAS(ia, assumed,
                        __float_as_int(fmaxf(__int_as_float(assumed), val)));
    } while (assumed != old);
}

// amax[0] = max_i |x[i]| (x bf16). Caller zeroes amax first (set_zero_f32).
extern "C" __global__ void absmax_bf16(const __nv_bfloat16 *__restrict__ x,
                                       float *__restrict__ amax, const long n) {
    float local = 0.0f;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long)gridDim.x * blockDim.x) {
        local = fmaxf(local, fabsf(__bfloat162float(x[i])));
    }
    for (int o = 16; o > 0; o >>= 1)
        local = fmaxf(local, __shfl_down_sync(0xffffffff, local, o));
    __shared__ float sh[32];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x < 32) {
        int nw = (blockDim.x + 31) / 32;
        float v = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
        for (int o = 16; o > 0; o >>= 1)
            v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
        if (threadIdx.x == 0) atomic_max_f32(amax, v);
    }
}

// y = e4m3(x * 448/amax); a_scale[0] = amax/448 (for cuBLASLt to multiply back).
extern "C" __global__ void quant_e4m3_dev(const __nv_bfloat16 *__restrict__ x,
                                          __nv_fp8_e4m3 *__restrict__ y,
                                          const float *__restrict__ amax,
                                          float *__restrict__ a_scale,
                                          const long n) {
    const float am = amax[0];
    const float inv = am > 0.0f ? 448.0f / am : 0.0f;
    const long g = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g == 0) a_scale[0] = am > 0.0f ? am / 448.0f : 1.0f;
    for (long i = g; i < n; i += (long)gridDim.x * blockDim.x) {
        y[i] = (__nv_fp8_e4m3)(__bfloat162float(x[i]) * inv);
    }
}

// =====================================================================
// GDN prep: everything between in_proj and the delta-rule scan, in one launch.
//   qkv  : (B*T, C=NK*D*2 + NV*D) bf16, raw in_proj_qkv output (q | k | v)
//   cw   : (C, 4) bf16 depthwise causal conv weights
//   bp,ap: (B*T, NV) bf16 raw beta / alpha projections ; a_log, dt: (NV) bf16
// Outputs: q (B*T,NK,D) f32 = l2norm(silu(conv q)) / sqrt(D) ; k f32 = l2norm(...);
//   kq (B*T,NK) f32 = k.q ; v (B*T,NV,D) bf16 ; beta, gexp (B*T,NV) f32.
// Block = (row, k-head), 128 threads (one per D=128 channel). NV/NK v-heads per k-head.
// =====================================================================
extern "C" __global__ void gdn_prep_bf16(
    const __nv_bfloat16 *__restrict__ qkv, const __nv_bfloat16 *__restrict__ cw,
    const __nv_bfloat16 *__restrict__ bp, const __nv_bfloat16 *__restrict__ ap,
    const __nv_bfloat16 *__restrict__ a_log, const __nv_bfloat16 *__restrict__ dt,
    float *__restrict__ q, float *__restrict__ k, float *__restrict__ kq,
    __nv_bfloat16 *__restrict__ v, float *__restrict__ beta, float *__restrict__ gexp,
    const int T, const int NK, const int NV
) {
    constexpr int D = 128;
    const int c = threadIdx.x;
    const int hk = blockIdx.x % NK;
    const long row = blockIdx.x / NK;
    const int t = (int)(row % T);
    const int C = 2 * NK * D + NV * D;
    const int rep = NV / NK;
    const int lo = t < 3 ? 3 - t : 0; // zero left-padding
    auto conv = [&](int ch) {
        float acc = 0.f;
        for (int i = lo; i < 4; ++i)
            acc += __bfloat162float(qkv[(row - 3 + i) * C + ch]) * __bfloat162float(cw[ch * 4 + i]);
        return fast_silu(acc);
    };
    const float qv = conv(hk * D + c);
    const float kv = conv(NK * D + hk * D + c);
    for (int r = 0; r < rep; ++r) {
        const int hv = hk * rep + r;
        v[(row * NV + hv) * D + c] = __float2bfloat16(conv(2 * NK * D + hv * D + c));
    }
    __shared__ float sh[4][3];
    const float a0 = warp_reduce_sum_f32(qv * qv), a1 = warp_reduce_sum_f32(kv * kv),
                a2 = warp_reduce_sum_f32(qv * kv);
    if ((c & 31) == 0) { sh[c >> 5][0] = a0; sh[c >> 5][1] = a1; sh[c >> 5][2] = a2; }
    __syncthreads();
    const float qn = rsqrtf(sh[0][0] + sh[1][0] + sh[2][0] + sh[3][0] + 1e-6f) * 0.08838834764831845f;
    const float kn = rsqrtf(sh[0][1] + sh[1][1] + sh[2][1] + sh[3][1] + 1e-6f);
    q[(row * NK + hk) * D + c] = qv * qn;
    k[(row * NK + hk) * D + c] = kv * kn;
    if (c == 0) kq[row * NK + hk] = (sh[0][2] + sh[1][2] + sh[2][2] + sh[3][2]) * qn * kn;
    if (c < rep) {
        const int hv = hk * rep + c;
        beta[row * NV + hv] = 1.f / (1.f + expf(-__bfloat162float(bp[row * NV + hv])));
        const float x = __bfloat162float(ap[row * NV + hv]) + __bfloat162float(dt[hv]);
        const float sp = fmaxf(x, 0.f) + log1pf(expf(-fabsf(x)));
        gexp[row * NV + hv] = expf(-expf(__bfloat162float(a_log[hv])) * sp);
    }
}

// =====================================================================
// GDN scan: exact token recurrence of the gated delta rule, ONE launch per layer.
// Block = (batch, v-head, 32-column tile); 128 threads. Warp r owns state rows
// [32r,32r+32), lane j owns column j: the (128x128) state lives in registers and
// columns are independent, so each token needs a single barrier (4-way reduce).
// Inputs are prefetched to shared memory L tokens at a time to amortize L2 latency.
//   S = S*g ; d = beta*(v - k.S) ; S += k d^T ; out = q.S = q.S_decayed + (q.k) d
// =====================================================================
#define L 16
extern "C" __global__ void gdn_scan_f32(const float*__restrict__ q,const float*__restrict__ k,const float*__restrict__ kq,
  const __nv_bfloat16*__restrict__ v,const float*__restrict__ beta,const float*__restrict__ gexp,float*__restrict__ out,
  const int T,const int NK,const int NV){
  constexpr int D=128,R=32;
  const int tile=blockIdx.x%4, h=(blockIdx.x/4)%NV, b=blockIdx.x/(4*NV), hk=h/(NV/NK);
  const int tid=threadIdx.x,r=tid>>5, j=tid&31, col=tile*32+j;
  __shared__ float sh[2][4][32][2]; __shared__ float4 Q[L][32],K[L][32]; __shared__ float V[L][32]; __shared__ float P[L][4];
  const float *q0=q+((long)b*T*NK+hk)*D,*k0=k+((long)b*T*NK+hk)*D,*kq0=kq+(long)b*T*NK+hk;
  const __nv_bfloat16*v0=v+((long)b*T*NV+h)*D+tile*32; float*op=out+((long)b*T*NV+h)*D+col;
  const float*b0=beta+(long)b*T*NV+h,*g0=gexp+(long)b*T*NV+h;
  float s[R],kk[R],ob[L]; 
#pragma unroll
  for(int i=0;i<R;i++){s[i]=0;kk[i]=0;}
  float d=0;
  for(int t0=0;t0<T;t0+=L){
    const int n=(T - t0 < L ? T - t0 : L);
    for(int x=tid;x<n*32;x+=128){int t=x>>5,e=x&31;
      Q[t][e]=((const float4*)(q0+(long)(t0+t)*NK*D))[e]; K[t][e]=((const float4*)(k0+(long)(t0+t)*NK*D))[e];
      V[t][e]=__bfloat162float(v0[(long)(t0+t)*NV*D+e]);}
    if(tid<n){long y=(long)(t0+tid)*NV;P[tid][0]=b0[y];P[tid][1]=g0[y];P[tid][2]=kq0[(long)(t0+tid)*NK];}
    __syncthreads();
    for(int t=0;t<n;t++){
      const float g=P[t][1], gd=g*d; float a[4]={0,0,0,0},c[4]={0,0,0,0};
      const float*kp=(const float*)K[t]+r*R,*qp=(const float*)Q[t]+r*R;
#pragma unroll
      for(int i=0;i<R;i++){
        const float x=fmaf(kk[i],gd,g*s[i]); s[i]=x; const float kn=kp[i]; kk[i]=kn;
        a[i&3]=fmaf(kn,x,a[i&3]); c[i&3]=fmaf(qp[i],x,c[i&3]);
      }
      float (*S)[32][2]=sh[t&1];
      S[r][j][0]=(a[0]+a[1])+(a[2]+a[3]); S[r][j][1]=(c[0]+c[1])+(c[2]+c[3]);
      __syncthreads();
      const float p=(S[0][j][0]+S[1][j][0])+(S[2][j][0]+S[3][j][0]);
      d=P[t][0]*(V[t][j]-p);
      if(r==(t&3)) op[(long)(t0+t)*NV*D]=(S[0][j][1]+S[1][j][1])+(S[2][j][1]+S[3][j][1])+P[t][2]*d;
    }
    __syncthreads();
  }
}
#undef L

// =====================================================================
// GDN scan, 4 tokens per step (exact). For tokens i of a step starting at state S0:
//   p_i = G(0..i) k_i.S0 + sum_{j<i} G(j+1..i) (k_i.k_j) d_j ;  d_i = beta_i (v_i - p_i)
//   o_i = G(0..i) q_i.S0 + sum_{j<=i} G(j+1..i) (q_i.k_j) d_j
//   S4  = G(0..3) S0 + sum_j G(j+1..3) k_j d_j^T
// so one barrier serves 4 tokens. gdn_dots supplies k_i.k_j and q_i.k_j.
// Block = (v-head, 32-column tile), 160 threads: warps 0-3 own 32 state rows each (registers),
// lane = column; warp 4 only streams inputs L2 -> shared, two steps ahead. T % 4 == 0.
// =====================================================================
// dots[(t*NK+hk)*8]: [0..2] = k_t.k_{t-1..t-3}, [4..7] = q_t.k_{t..t-3} (only within the group of 4)
extern "C" __global__ void gdn_dots(const float *__restrict__ q, const float *__restrict__ k, float *__restrict__ dots, const int NK) {
    const int c = threadIdx.x, hk = blockIdx.x % NK; const long t = blockIdx.x / NK;
    const int m = t & 3;
    __shared__ float sh[4][8];
    const float qv = q[(t * NK + hk) * 128 + c], k0 = k[(t * NK + hk) * 128 + c];
    float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    a[4] = qv * k0;
    for (int j = 1; j <= m; ++j) { const float kj = k[((t - j) * NK + hk) * 128 + c]; a[j - 1] = k0 * kj; a[4 + j] = qv * kj; }
#pragma unroll
    for (int i = 0; i < 8; ++i) { a[i] = warp_reduce_sum_f32(a[i]); if ((c & 31) == 0) sh[c >> 5][i] = a[i]; }
    __syncthreads();
    if (c < 8) dots[(t * NK + hk) * 8 + c] = sh[0][c] + sh[1][c] + sh[2][c] + sh[3][c];
}
extern "C" __global__ void gdn_scan4_f32(const float *__restrict__ q, const float *__restrict__ k, const float *__restrict__ dots,
    const __nv_bfloat16 *__restrict__ v, const float *__restrict__ beta, const float *__restrict__ gexp, float *__restrict__ out,
    const int T, const int NK, const int NV) {
    constexpr int D = 128, R = 32;
    const int tile = blockIdx.x % 4, h = (blockIdx.x / 4) % NV, hk = h / (NV / NK);
    const int r = threadIdx.x >> 5, j = threadIdx.x & 31, N = T / 4;
    // Ring of 4 steps; sh is double-buffered by step parity.
    __shared__ float4 K[4][4][32], Q[4][4][32], Dt[4][4][2], sh[2][4][2][32];
    __shared__ float V[4][4][32], P[4][4][2];
    if (r == 4) {
        const float4 *q0 = (const float4 *)(q + hk * D), *k0 = (const float4 *)(k + hk * D), *e0 = (const float4 *)(dots + hk * 8);
        const __nv_bfloat16 *v0 = v + h * D + tile * 32;
        float4 a[4], b[4], e; __nv_bfloat16 x[4]; float be = 0.f, ge = 0.f;
        auto load = [&](int s) {
            if (s >= N) return;
            const long t = 4L * s;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = q0[(t + i) * NK * 32 + j]; b[i] = k0[(t + i) * NK * 32 + j]; x[i] = v0[(t + i) * NV * D + j];
            }
            if (j < 8) e = e0[(t + (j >> 1)) * NK * 2 + (j & 1)];
            if (j < 4) { be = beta[(t + j) * NV + h]; ge = gexp[(t + j) * NV + h]; }
        };
        auto store = [&](int s) {
            if (s >= N) return;
            s &= 3;
#pragma unroll
            for (int i = 0; i < 4; ++i) { Q[s][i][j] = a[i]; K[s][i][j] = b[i]; V[s][i][j] = __bfloat162float(x[i]); }
            if (j < 8) Dt[s][j >> 1][j & 1] = e;
            if (j < 4) { P[s][j][0] = be; P[s][j][1] = ge; }
        };
        load(0); store(0); load(1);
        __syncthreads();
        for (int s = 0; s < N; ++s) { store(s + 1); load(s + 2); __syncthreads(); }
        return;
    }
    float *op = out + h * D + tile * 32 + j;
    float s[R]; float4 u[R / 4][4]; // state rows and the previous step's k
#pragma unroll
    for (int i = 0; i < R; ++i) s[i] = 0.f;
#pragma unroll
    for (int i = 0; i < R; ++i) u[i >> 2][i & 3] = make_float4(0.f, 0.f, 0.f, 0.f);
    float G = 1.f, e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f; // pending update: S = G*S + sum e_j k_j
    __syncthreads();
    for (int n = 0; n < N; ++n) {
        const int m = n & 3;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
        for (int w = 0; w < R / 4; ++w) {
            const int y = r * 8 + w;
            float x0 = s[4 * w] * G, x1 = s[4 * w + 1] * G, x2 = s[4 * w + 2] * G, x3 = s[4 * w + 3] * G;
#define UPD(e, i) { const float4 z = u[w][i]; x0 = fmaf(e, z.x, x0); x1 = fmaf(e, z.y, x1); x2 = fmaf(e, z.z, x2); x3 = fmaf(e, z.w, x3); }
            UPD(e0, 0) UPD(e1, 1) UPD(e2, 2) UPD(e3, 3)
#undef UPD
            s[4 * w] = x0; s[4 * w + 1] = x1; s[4 * w + 2] = x2; s[4 * w + 3] = x3;
#define DOT(acc, vv) acc = fmaf(vv.x, x0, acc); acc = fmaf(vv.y, x1, acc); acc = fmaf(vv.z, x2, acc); acc = fmaf(vv.w, x3, acc);
#define KQ(i, A, C) { const float4 z = K[m][i][y]; u[w][i] = z; DOT(A, z) const float4 f = Q[m][i][y]; DOT(C, f) }
            KQ(0, a0, c0) KQ(1, a1, c1) KQ(2, a2, c2) KQ(3, a3, c3)
#undef KQ
#undef DOT
        }
        float4(*S)[2][32] = sh[n & 1];
        S[r][0][j] = make_float4(a0, a1, a2, a3); S[r][1][j] = make_float4(c0, c1, c2, c3);
        __syncthreads();
        const float4 A0 = S[0][0][j], A1 = S[1][0][j], A2 = S[2][0][j], A3 = S[3][0][j];
        const float p0 = (A0.x + A1.x) + (A2.x + A3.x), p1 = (A0.y + A1.y) + (A2.y + A3.y),
                    p2 = (A0.z + A1.z) + (A2.z + A3.z), p3 = (A0.w + A1.w) + (A2.w + A3.w);
        const float g0 = P[m][0][1], g1 = P[m][1][1], g2 = P[m][2][1], g3 = P[m][3][1];
        const float G1 = g0 * g1, G2 = G1 * g2, g12 = g1 * g2, g23 = g2 * g3;
        const float4 D1 = Dt[m][1][0], D2 = Dt[m][2][0], D3 = Dt[m][3][0];
        const float d0 = P[m][0][0] * (V[m][0][j] - g0 * p0);
        const float d1 = P[m][1][0] * (V[m][1][j] - (G1 * p1 + g1 * D1.x * d0));
        const float d2 = P[m][2][0] * (V[m][2][j] - (G2 * p2 + g2 * D2.x * d1 + g12 * D2.y * d0));
        G = G2 * g3; e0 = g12 * g3 * d0; e1 = g23 * d1; e2 = g3 * d2;
        const float d3 = P[m][3][0] * (V[m][3][j] - (G * p3 + D3.x * e2 + D3.y * e1 + D3.z * e0));
        e3 = d3;
        float o;
        const float4 E = Dt[m][r][1];
        if (r == 0)      o = g0 * ((S[0][1][j].x + S[1][1][j].x) + (S[2][1][j].x + S[3][1][j].x)) + E.x * d0;
        else if (r == 1) o = G1 * ((S[0][1][j].y + S[1][1][j].y) + (S[2][1][j].y + S[3][1][j].y)) + E.x * d1 + E.y * g1 * d0;
        else if (r == 2) o = G2 * ((S[0][1][j].z + S[1][1][j].z) + (S[2][1][j].z + S[3][1][j].z)) + E.x * d2 + E.y * g2 * d1 + E.z * g12 * d0;
        else             o = G * ((S[0][1][j].w + S[1][1][j].w) + (S[2][1][j].w + S[3][1][j].w)) + E.x * d3 + E.y * e2 + E.z * e1 + E.w * e0;
        op[(long)(4 * n + r) * NV * D] = o;
    }
}

// =====================================================================
// Vision block glue (bf16 GEMMs, F32 residual stream).
// vis_add_ln: res += h + hb (skipped when !has_h) ; out = LN(res)*w + b, bf16.
// One block per row, 256 threads.
// =====================================================================
extern "C" __global__ void vis_add_ln(
    float *__restrict__ res, const __nv_bfloat16 *__restrict__ h,
    const __nv_bfloat16 *__restrict__ hb, const __nv_bfloat16 *__restrict__ w,
    const __nv_bfloat16 *__restrict__ b, __nv_bfloat16 *__restrict__ out,
    const int D, const int has_h, const float eps
) {
    constexpr int M = 16; // D <= 256*16
    const int tid = threadIdx.x, bs = blockDim.x;
    float *rr = res + (long)blockIdx.x * D;
    const __nv_bfloat16 *hr = h + (long)blockIdx.x * D;
    __nv_bfloat16 *o = out + (long)blockIdx.x * D;
    float x[M]; float sum = 0.f, sq = 0.f;
    int n = 0;
    for (int d = tid; d < D; d += bs, ++n) {
        float v = rr[d];
        if (has_h) { v += __bfloat162float(hr[d]) + __bfloat162float(hb[d]); rr[d] = v; }
        x[n] = v; sum += v;
    }
    __shared__ float sh[2][32]; __shared__ float mv[2];
    const int nw = bs / 32;
    auto reduce = [&](float v, int s) {
        v = warp_reduce_sum_f32(v);
        if ((tid & 31) == 0) sh[s][tid >> 5] = v;
        __syncthreads();
        if (tid < 32) { v = warp_reduce_sum_f32(tid < nw ? sh[s][tid] : 0.f); if (tid == 0) mv[s] = v / D; }
        __syncthreads();
        return mv[s];
    };
    const float mean = reduce(sum, 0);
    for (int i = 0; i < n; ++i) { x[i] -= mean; sq += x[i] * x[i]; }
    const float inv = rsqrtf(reduce(sq, 1) + eps);
    n = 0;
    for (int d = tid; d < D; d += bs, ++n)
        o[d] = __float2bfloat16(x[n] * inv * __bfloat162float(w[d]) + __bfloat162float(b[d]));
}

// qkv (N,3*H*D) bf16 (bias not yet added) -> q,k (2D-rotary, F32 math) and v, (N,H,D) bf16.
// cs: (N, D/2, 2) f32 interleaved cos/sin.  D <= 64 handled with 1 thread per element.
extern "C" __global__ void vis_qkv_rope(
    const __nv_bfloat16 *__restrict__ qkv, const __nv_bfloat16 *__restrict__ bias,
    const float *__restrict__ cosv, const float *__restrict__ sinv,
    __nv_bfloat16 *__restrict__ q, __nv_bfloat16 *__restrict__ k, __nv_bfloat16 *__restrict__ v,
    const int H, const int D
) {
    const int half = D / 2, HD = H * D;
    const long row = blockIdx.x;
    const __nv_bfloat16 *x = qkv + row * 3 * HD;
    auto get = [&](int c) { return __bfloat162float(x[c]) + __bfloat162float(bias[c]); };
    for (int i = threadIdx.x; i < H * half; i += blockDim.x) {
        const int h = i / half, e = i % half, lo = h * D + e, hi = lo + half;
        const float c = cosv[row * half + e], s = sinv[row * half + e];
        const float ql = get(lo), qh = get(hi), kl = get(HD + lo), kh = get(HD + hi);
        q[row * HD + lo] = __float2bfloat16(ql * c - qh * s);
        q[row * HD + hi] = __float2bfloat16(ql * s + qh * c);
        k[row * HD + lo] = __float2bfloat16(kl * c - kh * s);
        k[row * HD + hi] = __float2bfloat16(kl * s + kh * c);
        v[row * HD + lo] = __float2bfloat16(get(2 * HD + lo));
        v[row * HD + hi] = __float2bfloat16(get(2 * HD + hi));
    }
}

// x = gelu(x + bias), in place. tanh != 0 -> tanh approximation, else exact erf.
extern "C" __global__ void vis_bias_gelu(
    __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ bias,
    const int D, const int tanh_approx, const long n
) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        const float v = __bfloat162float(x[i]) + __bfloat162float(bias[i % D]);
        const float g = tanh_approx
            ? 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)))
            : 0.5f * v * (1.f + erff(v * 0.7071067811865476f));
        x[i] = __float2bfloat16(g);
    }
}

// res (N,D) f32 = h (bf16) + bias + pos (f32)
extern "C" __global__ void vis_embed_add(
    const __nv_bfloat16 *__restrict__ h, const __nv_bfloat16 *__restrict__ bias,
    const float *__restrict__ pos, float *__restrict__ res, const int D, const long n
) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
        res[i] = __bfloat162float(h[i]) + __bfloat162float(bias[i % D]) + pos[i];
}

// =====================================================================
// Fused hybrid decoder: f32 residual, tuned cuBLASLt GEMMs, glue kernels that emit
// the next GEMM's input directly (Q=1: E4M3 with one scale per token row; Q=0: bf16).
// GEMM outputs `m` are raw (unscaled) bf16; real value = m[t,c] * rs[t] * cs[c]
// where rs = row scale of the input and cs = per-output-channel weight scale.
// =====================================================================
__device__ __forceinline__ unsigned char to_e4m3(float x) { // |x| <= 448, saturating
    const float u = fabsf(x);
    unsigned c;
    if (u < 0.015625f) c = (unsigned)(u * 512.f + 0.5f);
    else { c = ((__float_as_uint(u) + (1u << 19)) >> 20) - 960u; if (c > 0x7Eu) c = 0x7Eu; }
    return (unsigned char)(c | ((__float_as_uint(x) >> 24) & 0x80u));
}
template <int M> __device__ __forceinline__ float block_reduce(float v, float *sh) { // M: 0 sum, 1 max
    const int tid = threadIdx.x, nw = blockDim.x / 32;
    v = M ? warp_reduce_max_f32(v) : warp_reduce_sum_f32(v);
    if ((tid & 31) == 0) sh[tid >> 5] = v;
    __syncthreads();
    v = (tid & 31) < nw ? sh[tid & 31] : 0.f; // every warp reduces: no second broadcast
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { const float y = __shfl_xor_sync(0xffffffffu, v, o); v = M ? fmaxf(v, y) : v + y; }
    __syncthreads();
    return v;
}
// Emit row values x[0..n) (column d = tid + i*bs) as bf16 or E4M3 + row scale.
template <int Q> __device__ __forceinline__ void emit_row(const float *x, int n, void *out, long base, float *os, long row, float *sh) {
    const int tid = threadIdx.x, bs = blockDim.x;
    if (Q) {
        float a = 0.f;
        for (int i = 0; i < n; ++i) a = fmaxf(a, fabsf(x[i]));
        a = block_reduce<1>(a, sh);
        const float inv = a > 0.f ? 448.f / a : 0.f;
        if (tid == 0) os[row] = a * (1.f / 448.f);
        unsigned char *o = (unsigned char *)out + base;
        for (int i = 0; i < n; ++i) o[tid + i * bs] = to_e4m3(x[i] * inv);
    } else {
        __nv_bfloat16 *o = (__nv_bfloat16 *)out + base;
        for (int i = 0; i < n; ++i) o[tid + i * bs] = __float2bfloat16(x[i]);
    }
}

// res += h*rs*cs ; out = rmsnorm(res) * (1 + w).  flags: 1 = has h, 2 = h is scaled.
template <int Q> __device__ __forceinline__ void dec_norm_impl(
    float *res, const __nv_bfloat16 *h, const float *rs, const float *cs, const __nv_bfloat16 *w,
    void *out, float *os, int D, int flags, float eps) {
    const long row = blockIdx.x; const int tid = threadIdx.x, bs = blockDim.x;
    __shared__ float sh[32];
    float x[8]; float ss = 0.f; int n = 0;
    float *r = res + row * D; const __nv_bfloat16 *hr = h + row * D;
    const float s = (flags & 2) ? rs[row] : 1.f;
    for (int d = tid; d < D; d += bs, ++n) {
        float v = r[d];
        if (flags & 1) { v += __bfloat162float(hr[d]) * s * ((flags & 2) ? cs[d] : 1.f); r[d] = v; }
        x[n] = v; ss += v * v;
    }
    const float inv = rsqrtf(block_reduce<0>(ss, sh) / D + eps);
    for (int i = 0; i < n; ++i) x[i] *= inv * (1.f + __bfloat162float(w[tid + i * bs]));
    emit_row<Q>(x, n, out, row * D, os, row, sh);
}
#define DEC_NORM(NAME, Q) extern "C" __global__ void NAME(float *res, const __nv_bfloat16 *h, const float *rs, const float *cs, \
    const __nv_bfloat16 *w, void *out, float *os, const int D, const int flags, const float eps) { dec_norm_impl<Q>(res, h, rs, cs, w, out, os, D, flags, eps); }
DEC_NORM(dec_norm_bf16, 0)
DEC_NORM(dec_norm_fp8, 1)

// out = silu(gate) * up, m = [gate | up] (T, 2I)
template <int Q> __device__ __forceinline__ void dec_silu_impl(const __nv_bfloat16 *m, const float *rs, const float *cs, void *out, float *os, int I) {
    const long row = blockIdx.x; const int tid = threadIdx.x, bs = blockDim.x;
    __shared__ float sh[32];
    float x[24]; int n = 0;
    const __nv_bfloat16 *g = m + row * 2 * I; const float s = Q ? rs[row] : 1.f;
    for (int d = tid; d < I; d += bs, ++n) {
        float a = __bfloat162float(g[d]) * s, b = __bfloat162float(g[d + I]) * s;
        if (Q) { a *= cs[d]; b *= cs[d + I]; }
        x[n] = fast_silu(a) * b;
    }
    emit_row<Q>(x, n, out, row * I, os, row, sh);
}
extern "C" __global__ void dec_silu_bf16(const __nv_bfloat16 *m, const float *rs, const float *cs, void *out, float *os, const int I) { dec_silu_impl<0>(m, rs, cs, out, os, I); }
extern "C" __global__ void dec_silu_fp8(const __nv_bfloat16 *m, const float *rs, const float *cs, void *out, float *os, const int I) { dec_silu_impl<1>(m, rs, cs, out, os, I); }

// gdn_prep on the merged projection m = [q k v | z | beta | alpha], stride W.
template <int Q> __device__ __forceinline__ void dec_gdn_prep_impl(
    const __nv_bfloat16 *m, const float *rs, const float *cs, const __nv_bfloat16 *cw,
    const __nv_bfloat16 *a_log, const __nv_bfloat16 *dt, float *q, float *k, float *kq,
    __nv_bfloat16 *v, float *beta, float *gexp, int NK, int NV) {
    constexpr int D = 128;
    const int c = threadIdx.x, hk = blockIdx.x % NK; const long row = blockIdx.x / NK;
    const int C = (2 * NK + NV) * D, W = C + NV * D + 2 * NV, rep = NV / NK, lo = row < 3 ? 3 - (int)row : 0;
    float rsc[4];
    for (int i = lo; i < 4; ++i) rsc[i] = Q ? rs[row - 3 + i] : 1.f;
    auto conv = [&](int ch) {
        float acc = 0.f;
        for (int i = lo; i < 4; ++i) acc += __bfloat162float(m[(row - 3 + i) * W + ch]) * rsc[i] * __bfloat162float(cw[ch * 4 + i]);
        return fast_silu(Q ? acc * cs[ch] : acc);
    };
    const float qv = conv(hk * D + c), kv = conv(NK * D + hk * D + c);
    for (int r = 0; r < rep; ++r) v[(row * NV + hk * rep + r) * D + c] = __float2bfloat16(conv((2 * NK + hk * rep + r) * D + c));
    __shared__ float sh[4][3];
    const float a0 = warp_reduce_sum_f32(qv * qv), a1 = warp_reduce_sum_f32(kv * kv), a2 = warp_reduce_sum_f32(qv * kv);
    if ((c & 31) == 0) { sh[c >> 5][0] = a0; sh[c >> 5][1] = a1; sh[c >> 5][2] = a2; }
    __syncthreads();
    const float qn = rsqrtf(sh[0][0] + sh[1][0] + sh[2][0] + sh[3][0] + 1e-6f) * 0.08838834764831845f;
    const float kn = rsqrtf(sh[0][1] + sh[1][1] + sh[2][1] + sh[3][1] + 1e-6f);
    q[(row * NK + hk) * D + c] = qv * qn;
    k[(row * NK + hk) * D + c] = kv * kn;
    if (c == 0) kq[row * NK + hk] = (sh[0][2] + sh[1][2] + sh[2][2] + sh[3][2]) * qn * kn;
    if (c < rep) {
        const int hv = hk * rep + c, cb = C + NV * D + hv, ca = cb + NV;
        const float bv = __bfloat162float(m[row * W + cb]) * rsc[3] * (Q ? cs[cb] : 1.f);
        const float x = __bfloat162float(m[row * W + ca]) * rsc[3] * (Q ? cs[ca] : 1.f) + __bfloat162float(dt[hv]);
        beta[row * NV + hv] = 1.f / (1.f + expf(-bv));
        gexp[row * NV + hv] = expf(-expf(__bfloat162float(a_log[hv])) * (fmaxf(x, 0.f) + log1pf(expf(-fabsf(x)))));
    }
}
#define DEC_PREP(NAME, Q) extern "C" __global__ void NAME(const __nv_bfloat16 *m, const float *rs, const float *cs, const __nv_bfloat16 *cw, \
    const __nv_bfloat16 *a_log, const __nv_bfloat16 *dt, float *q, float *k, float *kq, __nv_bfloat16 *v, float *beta, float *gexp, \
    const int NK, const int NV) { dec_gdn_prep_impl<Q>(m, rs, cs, cw, a_log, dt, q, k, kq, v, beta, gexp, NK, NV); }
DEC_PREP(dec_gdn_prep_bf16, 0)
DEC_PREP(dec_gdn_prep_fp8, 1)

// out[t] = concat_h rmsnorm(core[t,h])*w * silu(z[t,h]).  512 threads, NV=32, D=128: warp = 2 heads.
template <int Q> __device__ __forceinline__ void dec_gdn_gate_impl(const float *core, const __nv_bfloat16 *m, const float *rs, const float *cs,
    const __nv_bfloat16 *w, void *out, float *os, int NK, int NV, float eps) {
    constexpr int D = 128;
    const long row = blockIdx.x; const int l = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int C = (2 * NK + NV) * D, W = C + NV * D + 2 * NV;
    __shared__ float sh[32];
    const float s = Q ? rs[row] : 1.f;
    float y[8]; float a = 0.f;
    for (int i = 0; i < 2; ++i) {
        const int h = wp * 2 + i; const float *x = core + (row * NV + h) * D; float ss = 0.f;
        for (int e = 0; e < 4; ++e) { const float v = x[l + 32 * e]; y[i * 4 + e] = v; ss += v * v; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss / D + eps);
        for (int e = 0; e < 4; ++e) {
            const int ch = C + h * D + l + 32 * e;
            float z = __bfloat162float(m[row * W + ch]) * s; if (Q) z *= cs[ch];
            y[i * 4 + e] *= inv * __bfloat162float(w[l + 32 * e]) * fast_silu(z);
            a = fmaxf(a, fabsf(y[i * 4 + e]));
        }
    }
    float inv = 1.f;
    if (Q) { a = block_reduce<1>(a, sh); inv = a > 0.f ? 448.f / a : 0.f; if (threadIdx.x == 0) os[row] = a * (1.f / 448.f); }
    for (int i = 0; i < 2; ++i) for (int e = 0; e < 4; ++e) {
        const long o = row * NV * D + (wp * 2 + i) * D + l + 32 * e;
        if (Q) ((unsigned char *)out)[o] = to_e4m3(y[i * 4 + e] * inv); else ((__nv_bfloat16 *)out)[o] = __float2bfloat16(y[i * 4 + e]);
    }
}
#define DEC_GATE(NAME, Q) extern "C" __global__ void NAME(const float *core, const __nv_bfloat16 *m, const float *rs, const float *cs, \
    const __nv_bfloat16 *w, void *out, float *os, const int NK, const int NV, const float eps) { dec_gdn_gate_impl<Q>(core, m, rs, cs, w, out, os, NK, NV, eps); }
DEC_GATE(dec_gdn_gate_bf16, 0)
DEC_GATE(dec_gdn_gate_fp8, 1)

// m = [ (q|gate) x NH | k x NKV | v x NKV ], head dim 256. QK-norm, partial rotary (64), bf16 out.
// Block = (row, item), item < NH: q head; else k/v head. 256 threads.
template <int Q> __device__ __forceinline__ void dec_attn_prep_impl(const __nv_bfloat16 *m, const float *rs, const float *cs,
    const __nv_bfloat16 *qw, const __nv_bfloat16 *kw, const float *cosv, const float *sinv,
    __nv_bfloat16 *q, __nv_bfloat16 *k, __nv_bfloat16 *v, int NH, int NKV, float eps) {
    constexpr int D = 256, RD = 64;
    const int e = threadIdx.x, it = blockIdx.x % (NH + NKV); const long row = blockIdx.x / (NH + NKV);
    const long W = (2 * NH + 2 * NKV) * D; const float s = Q ? rs[row] : 1.f;
    auto get = [&](int c) { float x = __bfloat162float(m[row * W + c]) * s; return Q ? x * cs[c] : x; };
    const bool isq = it < NH; const int h = isq ? it : it - NH;
    __shared__ float sh[32]; __shared__ float rb[RD];
    float x = get(isq ? h * 2 * D + e : (2 * NH + h) * D + e);
    x *= rsqrtf(block_reduce<0>(x * x, sh) / D + eps) * (1.f + __bfloat162float((isq ? qw : kw)[e]));
    if (e < RD) rb[e] = x;
    __syncthreads();
    if (e < RD) {
        const int i = e & 31; const float c = cosv[row * 32 + i], n = sinv[row * 32 + i];
        x = e < 32 ? rb[i] * c - rb[i + 32] * n : rb[i + 32] * c + rb[i] * n;
    }
    if (isq) q[(row * NH + h) * D + e] = __float2bfloat16(x);
    else { k[(row * NKV + h) * D + e] = __float2bfloat16(x); v[(row * NKV + h) * D + e] = __float2bfloat16(get((2 * NH + NKV + h) * D + e)); }
}
#define DEC_APREP(NAME, Q) extern "C" __global__ void NAME(const __nv_bfloat16 *m, const float *rs, const float *cs, const __nv_bfloat16 *qw, const __nv_bfloat16 *kw, \
    const float *cosv, const float *sinv, __nv_bfloat16 *q, __nv_bfloat16 *k, __nv_bfloat16 *v, const int NH, const int NKV, const float eps) { \
    dec_attn_prep_impl<Q>(m, rs, cs, qw, kw, cosv, sinv, q, k, v, NH, NKV, eps); }
DEC_APREP(dec_attn_prep_bf16, 0)
DEC_APREP(dec_attn_prep_fp8, 1)

// out = attn * sigmoid(gate); rows >= T (GEMM padding) are zeroed.
template <int Q> __device__ __forceinline__ void dec_attn_gate_impl(const __nv_bfloat16 *a, const __nv_bfloat16 *m, const float *rs, const float *cs,
    void *out, float *os, int NH, int NKV, int T) {
    constexpr int D = 256;
    const long row = blockIdx.x, W = (2 * NH + 2 * NKV) * D; const int HD = NH * D;
    __shared__ float sh[32];
    float x[8]; int n = 0; const bool real = row < T; const float s = Q && real ? rs[row] : 1.f;
    for (int d = threadIdx.x; d < HD; d += blockDim.x, ++n) {
        if (!real) { x[n] = 0.f; continue; }
        const int c = (d / D) * 2 * D + D + d % D;
        float g = __bfloat162float(m[row * W + c]) * s; if (Q) g *= cs[c];
        x[n] = __bfloat162float(a[row * HD + d]) / (1.f + expf(-g));
    }
    emit_row<Q>(x, n, out, row * HD, os, row, sh);
}
#define DEC_AGATE(NAME, Q) extern "C" __global__ void NAME(const __nv_bfloat16 *a, const __nv_bfloat16 *m, const float *rs, const float *cs, \
    void *out, float *os, const int NH, const int NKV, const int T) { dec_attn_gate_impl<Q>(a, m, rs, cs, out, os, NH, NKV, T); }
DEC_AGATE(dec_attn_gate_bf16, 0)
DEC_AGATE(dec_attn_gate_fp8, 1)

// Weight quantization, one scale per output channel (row). Load time only.
extern "C" __global__ void quant_rows_e4m3(const __nv_bfloat16 *w, unsigned char *out, float *os, const int D) {
    const long row = blockIdx.x; const int bs = blockDim.x;
    __shared__ float sh[32];
    float a = 0.f;
    for (int d = threadIdx.x; d < D; d += bs) a = fmaxf(a, fabsf(__bfloat162float(w[row * D + d])));
    a = block_reduce<1>(a, sh);
    const float inv = a > 0.f ? 448.f / a : 0.f;
    if (threadIdx.x == 0) os[row] = a * (1.f / 448.f);
    for (int d = threadIdx.x; d < D; d += bs) out[row * D + d] = to_e4m3(__bfloat162float(w[row * D + d]) * inv);
}

// Page u8 (H,W,3) -> normalized bf16 patches (gh*gw, 3*tp*P*P) in merge-window order:
// rows (h/m, w/m, mh, mw), columns (c, t, py, px). The frame is repeated over t.
extern "C" __global__ void vis_patchify(const unsigned char *__restrict__ img, const float *__restrict__ mean, const float *__restrict__ std_,
    __nv_bfloat16 *__restrict__ out, const int gh, const int gw, const int P, const int m, const int tp) {
    const int row = blockIdx.x, W = gw * P, win = row / (m * m), in = row % (m * m);
    const int y0 = (win / (gw / m) * m + in / m) * P, x0 = (win % (gw / m) * m + in % m) * P;
    for (int i = threadIdx.x; i < 3 * P * P; i += blockDim.x) {
        const int c = i / (P * P), py = (i / P) % P, px = i % P;
        const float v = (img[((long)(y0 + py) * W + x0 + px) * 3 + c] * (1.f / 255.f) - mean[c]) / std_[c];
        for (int t = 0; t < tp; ++t) out[((long)row * 3 * tp + c * tp + t) * P * P + py * P + px] = __float2bfloat16(v);
    }
}
