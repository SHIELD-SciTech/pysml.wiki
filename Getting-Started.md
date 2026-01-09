# Getting Started

This guide installs PySML, verifies the environment, and runs a minimal model.

## Requirements
- Python 3.8+
- NumPy 1.20+
- Optional: CuPy (CUDA) or dpnp/dpctl (Intel XPU)

## Install
CPU only:
```bash
pip install numpy
```

CUDA:
```bash
pip install cupy-cuda11x  # or cupy-cuda12x
```

Intel XPU:
```bash
pip install dpnp dpctl
```

From source:
```bash
git clone https://github.com/SHIELD-SciTech/pysml.git
cd pysml
pip install -e .
python -c "import pysml; print('PySML', pysml.__version__)"
```

## Hello Tensor
```python
import pysml
from pysml import Tensor
import pysml.dtype as dtype

a = Tensor([[1, 2], [3, 4]], dtype=dtype.fp32())
b = Tensor([[4, 3], [2, 1]], dtype=dtype.fp32())
print(pysml.add(a, b))
```

## Autograd quick check
```python
from pysml import Tensor
import pysml
import pysml.dtype as dtype

x = Tensor([[1.0, 2.0]], dtype=dtype.fp32(), requires_grad=True)
w = Tensor([[3.0], [4.0]], dtype=dtype.fp32(), requires_grad=True)

y = pysml.matmul(x, w)
loss = pysml.mean(y)
loss.backward()
print("x.grad:", x.grad)
print("w.grad:", w.grad)
```

## Minimal MLP
```python
import pysml
from pysml import Tensor, nn, optim
import pysml.dtype as dtype

class MLP(nn.Module):
    def __init__(self, d_in, d_hid, d_out):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_out)
    def forward(self, x):
        return self.fc2(pysml.relu(self.fc1(x)))

model = MLP(10, 64, 2)
opt = optim.AdamW(model.parameters(), lr=1e-3)

x = Tensor([[0.1]*10], dtype=dtype.fp32())
y = model(x)
loss = pysml.mean(y)
opt.zero_grad()
loss.backward()
opt.step()
```

## Move to GPU/XPU
```python
x = Tensor([[1., 2.]], dtype=dtype.fp32(), device="cuda")
x = x.to("cuda:0")      # or "xpu:0"
x = x.cuda()             # convenience
```

If a backend is missing, install the matching dependency (CuPy for CUDA, dpnp/dpctl for XPU) and retry.
