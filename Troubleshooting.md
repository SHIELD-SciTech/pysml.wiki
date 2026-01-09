# Troubleshooting

Common issues and quick checks when working with PySML.

## Backend not found
- Symptom: `ImportError` for CuPy or dpnp/dpctl; tensors fail on `cuda`/`xpu`.
- Fix: Install matching backend (`cupy-cuda11x`/`12x` for CUDA, `dpnp` + `dpctl` for XPU) and restart.

## Device mismatch
- Symptom: Ops fail when mixing CPU and GPU/XPU tensors.
- Fix: Move inputs to the same device (`tensor.to("cuda:0")`, `.cuda()`, `.xpu()`); keep dataloaders consistent.

## Dtype surprises
- Default dtype is `bf16`; specify `dtype=dtype.fp32()` if you need fp32.
- Ensure losses/targets match expected dtype (e.g., class indices for CrossEntropy).

## Gradients are None
- Ensure tensors feeding `backward()` have `requires_grad=True`.
- Check that ops are differentiable; some in-place paths may drop grad if buffers are reused.

## Distributed hiccups
- Symptom: Hanging on init.
- Fix: Verify `master_addr/master_port`, unique ports per run (`ddp.utils.get_free_port()`), and matching `world_size`.
- For multi-device launches, confirm devices exist (`cuda:{i}`, `xpu:{i}`) and counts are sufficient.

## Version/path confusion
- Confirm you import the intended package: `python -c "import pysml; print(pysml.__file__)"`.
- If you recently removed duplicates, reinstall editable mode to refresh paths: `pip install -e .`.

## Debug tips
- Print shapes/devices early in the model forward.
- Use smaller inputs to isolate numerical issues.
- Call `Tensor.zero_grad()` between steps to avoid gradient accumulation surprises.
