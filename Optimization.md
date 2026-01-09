# Optimization

PySML ships common optimizers and learning-rate schedulers with PyTorch-like APIs.

## Optimizers
Available in `pysml.optim`:
- `SGD`
- `Adam`, `AdamW`

Example:
```python
from pysml import optim

optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
for x, y in dataloader:
    optimizer.zero_grad()
    pred = model(x)
    loss = criterion(pred, y)
    loss.backward()
    optimizer.step()
```

## Learning-rate schedulers
Available in `pysml.optim.lr_scheduler`:
- StepLR, MultiStepLR, ExponentialLR
- CosineAnnealingLR, CosineAnnealingWarmRestarts
- LinearLR, ConstantLR, OneCycleLR

Example:
```python
from pysml.optim import lr_scheduler

scheduler = lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
for epoch in range(num_epochs):
    train_one_epoch()
    scheduler.step()
```

## Saving optimizer state
Use `optimizer.state_dict()` with `save_load.save_checkpoint` to persist training:
```python
from pysml import save_load

save_load.save_checkpoint(model, optimizer, "ckpt.pkl", epoch=epoch, loss=loss)
```
