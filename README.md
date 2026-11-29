# Implementing PyTorch's Internals: `nn.GRU` to a Custom CUDA Kernel

I started from a single `nn.GRU` call in my liquidity prediction model and worked my way down to the GPU: tracing what PyTorch runs, rebuilding the GRU by hand, and finally replacing its per-step gate maths with my own fused CUDA kernel, plugged back into PyTorch as a C++/CUDA extension.

The GRU used throughout is my own: the model from my commodity ETF liquidity prediction project, which I built and trained myself (`nn.GRU(22, 16)` + `nn.Linear(16, 1)`, 22 daily features, 20-day windows). The kernel is benchmarked at that model's real size, `(32, 20, 22)`, and can load its trained weights.

## What this project covers

- **GRU maths and implementation**: the gate equations and PyTorch's exact conventions
- **Naive GRU**: the forward pass rebuilt by hand in plain PyTorch
- **Custom CUDA kernel**: the per-step gate maths fused into a single launch
- **PyTorch C++/CUDA extension**: C++ wrapper, input checks, pybind11 bindings, JIT build
- **Profiling and benchmarking**: correctness checks against `nn.GRU`, CUDA-event timing against naive, PyTorch's fallback and cuDNN

---

## Status

| Part | Status |
|---|---|
| Naive GRU, checked against `nn.GRU` | done |
| Benchmark (naive vs `nn.GRU`) | done |
| Fused CUDA kernel | done |
| Benchmark against the kernel | done |

---

## How the project progressed

### 1. Started with `nn.GRU`
My liquidity prediction model used PyTorch's built-in GRU:
```python
gru = nn.GRU(22, 16, batch_first=True)
out, h_n = gru(x)          # x: (32, 20, 22)
```

### 2. Traced what it runs on the GPU
I profiled `nn.GRU` and found it runs through three different paths depending on settings:
- **cuDNN** (default): NVIDIA's library runs the whole GRU.
- **PyTorch fallback** (cuDNN disabled): cuBLAS matmuls plus one fused gate kernel per step.
- **Plain PyTorch ops**: cuBLAS matmuls plus ~10 small kernels per step for the gate maths.

These became the baselines to compare against.

### 3. Rebuilt the GRU by hand (`naive_gru`)
I reimplemented the forward pass with plain PyTorch ops, matching PyTorch's conventions (gate order `r, z, n`, reset gate applied after the matmul) and using the same weights as `nn.GRU`. It matches `nn.GRU` exactly and became my correctness reference and "before" baseline.

### 4. Wrote a fused CUDA kernel for the gate maths
Each time step is two matmuls followed by element-wise gate maths. I kept the matmuls in cuBLAS and replaced the ~10 small gate kernels with **one fused kernel**:
- one thread per output element `h_new[b, j]` (512 threads per step),
- computes `r`, `z`, `n` and the new hidden state in a single launch,
- coalesced memory access.

### 5. Plugged it back into PyTorch
- C++ wrapper with input checks (`TORCH_CHECK`), launched on PyTorch's CUDA stream.
- Exposed to Python with pybind11.
- JIT-compiled with `torch.utils.cpp_extension.load()`.
- `custom_gru`: cuBLAS matmuls + my kernel, a drop-in for the `nn.GRU` forward pass.

### 6. Verified and benchmarked it
- **Correctness:** matches `nn.GRU` across all outputs, max absolute difference **~6.9 × 10⁻⁶**.
- **Benchmark:** compared naive, PyTorch fallback, cuDNN and my kernel across batch sizes and sequence lengths on an NVIDIA T4 (CUDA-event timing, warm-up, averaged over 50 calls, 3 runs).

---

## Results

<!-- Fill in from GRU_Benchmark.py output -->

| batch | seq | naive (ms) | fallback (ms) | cuDNN (ms) | custom (ms) | vs naive | vs cuDNN |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 20 | 4.115 | 1.109 | 0.207 | 2.159 | 1.91x | 0.10x |
| 32 | 100 | 20.542 | 4.736 | 0.187 | 9.826 | 2.09x | 0.02x |
| 256 | 100 | 20.231 | 4.841 | 0.210 | 9.671 | 2.09x | 0.02x |
| 1024 | 100 | 20.163 | 4.791 | 0.677 | 9.710 | 2.08x | 0.07x |
## Conclusion

This project rebuilds one small part of what cuDNN does for a GRU: fusing the per-step gate maths into a single kernel. Even that one piece meant working through the GRU maths and PyTorch's exact conventions, tracing which libraries `nn.GRU` actually calls, writing and debugging a CUDA kernel, wiring it into PyTorch through a C++ extension, and building a benchmark that checks correctness before timing anything.

cuDNN goes much further than that. It runs the whole time-step loop on the GPU, keeps the recurrent weights in on-chip memory across steps, and picks the best algorithm for each GPU and input shape. Doing just the fused gate step by hand made it clear how heavily optimised PyTorch and NVIDIA's libraries already are, and how much engineering sits behind a single call to `nn.GRU`.

Building this gave me a real appreciation for the low-level work underneath deep learning, and for the NVIDIA engineers who built it: CUDA, first released in 2007, and the libraries built on top of it, such as cuBLAS and cuDNN. That software stack is a big part of why deep learning took off on NVIDIA GPUs, starting with AlexNet in 2012, and ultimately of why NVIDIA became the leading AI hardware company.

---

## Running it

| File | What it does |
|---|---|
| `GRU_Kernel.cu` | CUDA kernel, C++ wrapper, pybind11 binding |
| `GRU_Kernel.py` | builds the extension; `custom_gru` |
| `GRU_Benchmark.py` | correctness checks and benchmarks |

Requires an NVIDIA GPU, CUDA (`nvcc`), PyTorch with CUDA, and `ninja`.

```bash
python GRU_Benchmark.py                              # random weights, same shape
python GRU_Benchmark.py --weights liquidity_gru.pt   # trained model weights
```

The first run compiles the extension (about 1–2 minutes).
