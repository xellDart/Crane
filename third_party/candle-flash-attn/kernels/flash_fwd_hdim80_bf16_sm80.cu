// Crane addition (not in upstream flash-attention): head size 80, bf16, non-causal.
// See run_mha_fwd in flash_api.cu for when it is used.

#include "flash_fwd_launch_template.h"

template<>
void run_mha_fwd_<cutlass::bfloat16_t, 80, false>(Flash_fwd_params &params, cudaStream_t stream) {
    run_mha_fwd_hdim80<cutlass::bfloat16_t, false>(params, stream);
}
