%%writefile GRU_Kernel.cu
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void gru_pointwise_kernel(
    const float* gi,
    const float* gh,
    const float* h,
    float* h_new,
    int batch,
    int hidden)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * hidden) return;

    int b = idx / hidden;
    int j = idx % hidden;
    int row = b * 3 * hidden;

    float r = 1.0f / (1.0f + expf(-(gi[row + j]          + gh[row + j])));
    float z = 1.0f / (1.0f + expf(-(gi[row + hidden + j] + gh[row + hidden + j])));
    float n = tanhf(gi[row + 2 * hidden + j] + r * gh[row + 2 * hidden + j]);
    h_new[b * hidden + j] = (1.0f - z) * n + z * h[b * hidden + j];
}

torch::Tensor gru_pointwise(torch::Tensor gi, torch::Tensor gh, torch::Tensor h) {
    TORCH_CHECK(gi.is_cuda() && gh.is_cuda() && h.is_cuda(), "tensors must be on the GPU");
    TORCH_CHECK(gi.is_contiguous() && gh.is_contiguous() && h.is_contiguous(), "tensors must be contiguous");
    TORCH_CHECK(gi.scalar_type() == torch::kFloat32 &&
                gh.scalar_type() == torch::kFloat32 &&
                h.scalar_type()  == torch::kFloat32, "float32 only");
    TORCH_CHECK(h.dim() == 2, "h must be (batch, hidden)");

    int batch  = h.size(0);
    int hidden = h.size(1);
    TORCH_CHECK(gi.size(0) == batch && gi.size(1) == 3 * hidden, "gi must be (batch, 3*hidden)");
    TORCH_CHECK(gh.size(0) == batch && gh.size(1) == 3 * hidden, "gh must be (batch, 3*hidden)");

    auto h_new = torch::empty_like(h);

    int total   = batch * hidden;
    int threads = 256;
    int blocks  = (total + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();

    gru_pointwise_kernel<<<blocks, threads, 0, stream>>>(
        gi.data_ptr<float>(), gh.data_ptr<float>(),
        h.data_ptr<float>(),  h_new.data_ptr<float>(),
        batch, hidden);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return h_new;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gru_pointwise", &gru_pointwise, "GRU gate maths (fused)");
}
