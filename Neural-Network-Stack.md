# Neural Network Stack

PySML mirrors PyTorch-style modules while keeping internals lightweight. `Module` and `Parameter` live in `nn/module.py`; layers are organized under `nn/`.

## Modules & parameters
```python
from pysml import nn

class MLP(nn.Module):
    def __init__(self, d_in, d_hid, d_out):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_out)
    def forward(self, x):
        return self.fc2(nn.ReLU()(self.fc1(x)))

model = MLP(10, 64, 2)
params = list(model.parameters())
```
- `Parameter` inherits `Tensor` and tracks gradients by default.
- Register buffers with `register_buffer`; use containers (`Sequential`, `ModuleList`, `ModuleDict`) for composition.

## Layers & components
- **Linear**: `Linear`, `Bilinear`
- **Convolution**: `Conv1d`, `Conv2d`, `ConvTranspose1d`, `ConvTranspose2d`
- **Embedding**: `Embedding`
- **Attention**: `MultiheadAttention`, `ScaledDotProductAttention`
- **Normalization**: `LayerNorm`, `RMSNorm`, `BatchNorm1d`, `BatchNorm2d`, `GroupNorm`
- **Activations**: `ReLU`, `GELU`, `SiLU`, `Sigmoid`, `Tanh`, `Softmax`, `LogSoftmax`, `LeakyReLU`, `Mish`
- **Dropout**: `Dropout`, `Dropout2d`
- **Pooling**: `MaxPool1d/2d`, `AvgPool1d/2d`, `AdaptiveAvgPool1d/2d`
- **Losses**: `CrossEntropyLoss`, `MSELoss`, `L1Loss`, `BCELoss`, `BCEWithLogitsLoss`, `NLLLoss`, `KLDivLoss`, `SmoothL1Loss`

## Usage tips
- Place modules on devices via their parameters: `model = model.cuda()` after creating parameters on CPU, or construct tensors directly on the target device.
- Use standard forward calls; hooks (`register_forward_hook`, etc.) follow the patterns in `Module`.
- Export/import weights with `state_dict()` / `load_state_dict()`; see `save_load.py` for checkpoint helpers.
