# Tensor & Autograd

PySML tensors wrap backend arrays (NumPy/CuPy/dpnp) with device, dtype, and gradient tracking. Autograd records backward closures per op.

## Creating tensors
```python
from pysml import Tensor
import pysml.dtype as dtype

t = Tensor([[1, 2, 3]], dtype=dtype.fp32())         # CPU by default
u = Tensor([[1, 2, 3]], dtype=dtype.fp16(), device="cuda")
v = Tensor([[1, 2, 3]], dtype=dtype.bf16(), device="xpu:0")
```
- Default dtype is `bf16` (see `DEFAULT_DTYPE` in `tensor.py`).
- Device strings: `"cpu"`, `"cuda"`, `"cuda:0"`, `"xpu"`, `"xpu:0"`.

## Device movement
```python
x = t.to("cuda:0")
x = x.cuda()         # convenience
x = x.xpu(1)         # move to XPU device 1
```

## Gradients
```python
x = Tensor([[1., 2.]], requires_grad=True)
w = Tensor([[3.], [4.]], requires_grad=True)
y = pysml.matmul(x, w)
loss = pysml.mean(y)
loss.backward()
print(x.grad)
```
- `requires_grad=True` tracks history; `Tensor.backward()` walks the graph.
- `Tensor.grad` stores the accumulated gradient; `Tensor.zero_grad()` clears it.
- `register_post_backward_hook(hook)` runs hooks after gradients are computed.

## Ops with autograd
Most ops live in `pysml.engine` and are surfaced at package level:
- Arithmetic: `add`, `subtract`, `multiply`, `divide`, `power`, `negative`
- Linear algebra: `matmul`, `transpose`, `reshape`, `concatenate`, `stack`, `split`
- Activations: `relu`, `gelu`, `silu`, `sigmoid`, `tanh`, `softmax`, `log_softmax`
- Norms: `layer_norm`, `rms_norm`, `batch_norm`, `group_norm`
- Reductions: `sum`, `mean`, `max`, `min`
- Misc: `dropout`, `embedding`, `exp`, `log`, `sqrt`, `abs`, `clip`, `sin`, `cos`

## Custom ops
Because autograd is explicit, you can compose new functions by wiring forward ops; if you need a custom backward, register it in `autograd.py` and attach via `engine._attach_grad_fn` pattern. Keep shapes/devices consistent with the active backend.
