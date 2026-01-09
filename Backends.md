# Backends

PySML runs on CPU (NumPy), NVIDIA CUDA (CuPy), and Intel XPU (dpnp/dpctl) from one operator surface.

## Devices & strings
- `"cpu"`
- `"cuda"`, `"cuda:0"`, `"cuda:1"`, ...
- `"xpu"`, `"xpu:0"`, ...

## Dependencies
- CPU: `numpy`
- CUDA: `cupy-cuda11x` or `cupy-cuda12x`
- XPU: `dpnp`, `dpctl`

Install the matching backend before constructing tensors on that device.

## Precision mapping
Backends expose `precision` maps for `fp32`, `fp16`, `bf16`. The default dtype in PySML is `bf16` (see `DEFAULT_DTYPE` in `tensor.py`).

## Buffer pooling
GPU/XPU allocations use a buffer pool (`memory_pool.py`) to reuse device memory. Pools are backend-aware and fall back gracefully if reuse fails.

## Backend selection
Ops dispatch based on tensor backends. Mixed-device inputs prefer the highest-priority backend (`cpu` < `xpu` < `cuda` in `engine.backend_priority`). Keep inputs on the same device for best performance.

## Utilities
Backends expose helpers like `device_count()` (CUDA/XPU) and `asarray` conversions. CPU backend converts CuPy/dpnp arrays to NumPy automatically when moving to CPU.
