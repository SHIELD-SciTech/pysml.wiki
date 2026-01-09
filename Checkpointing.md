# Checkpointing

Use `pysml.save_load` to persist tensors, models, and optimizers across runs.

## Basic save/load
```python
from pysml import save_load

state = {"foo": 1}
save_load.save(state, "state.pkl")
restored = save_load.load("state.pkl")
```

## Model state
```python
model_state = model.state_dict()
save_load.save(model_state, "model.pkl")
model.load_state_dict(save_load.load("model.pkl"))
```

## Optimizer + model checkpoint
```python
from pysml import save_load

save_load.save_checkpoint(
    model,
    optimizer,
    "ckpt.pkl",
    epoch=epoch,
    loss=loss,
    distributed_state={"rank": rank},
)

# Restore
ckpt = save_load.load("ckpt.pkl")
model.load_state_dict(ckpt["model_state_dict"], strict=True)
optimizer.load_state_dict(ckpt["optimizer_state_dict"])
```

## Map location
`load(..., map_location=...)` lets you remap devices when restoring (e.g., GPU -> CPU).

## Parallel strategy
If `pysml.ddp.config.partition_config.ParallelStrategy` is available, strategy metadata can be serialized/deserialized via `save_checkpoint`.
