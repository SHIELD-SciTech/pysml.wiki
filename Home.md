# PySML Wiki

Welcome to the PySML wiki. This index collects entry points for learning, using, and extending the Python SHIELD Machine Learning Framework.

## Quick Links
- **Overview**: Purpose, design goals, and supported backends.
- **Getting Started**: Installation, minimal tensor examples, and a first MLP.
- **Tensor & Autograd**: Tensor API, dtypes, device movement, backward graph, and custom ops.
- **Neural Network Stack**: Modules, parameters, layers, losses, activations, normalization, pooling, attention.
- **Optimization**: Optimizers (SGD, Adam, AdamW) and LR schedulers (Step, MultiStep, Cosine, OneCycle, etc.).
- **Distributed Training**: DDP, pipeline parallel, hybrid parallel, launch utilities, and comm backend setup.
- **Backends**: CPU (NumPy), CUDA (CuPy), XPU (dpnp/dpctl), precision handling, buffer pooling.
- **Examples**: RWKV models, chatbot training, distributed training patterns.
- **Checkpointing**: save/load tensors, state_dicts, and distributed strategy metadata.
- **Troubleshooting**: Common pitfalls, shape/dtype/device checks, and debugging tips.

## Audience & Scope
- **Internal-first**: Designed for S.H.I.E.L.D. AI research; external use requires prior permission.
- **Users**: Researchers and engineers prototyping new architectures, writing custom ops, or running mixed-device experiments.
- **Non-goals**: Drop-in replacement for PyTorch; we optimize for transparency and control over convenience.

## Contributing
- Follow existing style in `pysml/` modules.
- Keep docs in sync with public APIs (`__init__.py`, `nn/__init__.py`, `optim/__init__.py`, `ddp/__init__.py`).
- Document backend requirements (NumPy, CuPy, dpnp/dpctl) and distributed assumptions.

## Next Steps
1) Read **Overview** and **Getting Started**.
2) Try the **Examples** (RWKV small or chatbot) to validate your setup.
3) Explore **Distributed Training** if targeting multi-GPU/XPU or hybrid runs.

