# Examples

PySML ships runnable scripts under `examples/` to validate your setup and showcase patterns.

## Getting Started
```bash
python examples/getting_started.py
```
Minimal tensor and autograd walkthrough.

## RWKV (small)
```bash
python examples/rwkv.py
```
Builds a lightweight RWKV model for text generation.

## RWKV 80M Chatbot
```bash
python examples/train_chatbot.py
```
Trains the bundled 80M-parameter RWKV chatbot; adjust device strings for your hardware.

## Distributed Training Patterns
```bash
python examples/distributed_training.py
```
Demonstrates data/pipeline parallel usage and process group setup.
