# Overview

PySML (Python SHIELD Machine Learning Framework) is S.H.I.E.L.D. AI's research-grade deep learning stack. It mirrors PyTorch ergonomics but favors transparency and explicit control: tensors track devices and dtypes, autograd is minimal and hackable, and distributed execution works across CPU, NVIDIA CUDA, and Intel XPU without relying on torch.distributed.

## Design Goals
- **Transparency first**: Lightweight autograd where each op wires its own backward closure.
- **Multi-backend parity**: One operator surface backed by NumPy (CPU), CuPy (CUDA), and dpnp/dpctl (XPU).
- **Composable modules**: PyTorch-like `Module`/`Parameter` patterns, layers, losses, and schedulers.
- **Distributed without heavy deps**: Pure-Python DDP, pipeline, and hybrid parallel for heterogeneous clusters.
- **Research velocity**: Quick to prototype custom ops, layers, and model families (e.g., bundled RWKV examples).

## Core Components
- **Tensor & Autograd** (`tensor.py`, `engine.py`, `autograd.py`): device-aware tensors, ops, and backward graph.
- **Backends** (`cpu/`, `cuda/`, `xpu/`): shared operator API, precision maps, buffer pooling for accelerators.
- **NN Stack** (`nn/`): modules, containers, linear/conv/attention, norms, activations, pooling, dropout, losses.
- **Optim & Schedulers** (`optim/`): SGD, Adam, AdamW plus Step/MultiStep/Exponential/Cosine/OneCycle/Linear/Constant schedulers.
- **Distributed** (`ddp/`): process group setup, DDP, pipeline parallel, hybrid parallel, launch helpers, samplers.
- **Examples** (`examples/`): RWKV small/80M, chatbot training, distributed training patterns, getting-started demo.
- **Checkpointing** (`save_load.py`): save/load tensors, state_dicts, and optional parallel strategy metadata.

## Versioning
Current package version: `0.1.0` (see `__init__.py`).
