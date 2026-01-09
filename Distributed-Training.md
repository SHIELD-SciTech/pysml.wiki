# Distributed Training

PySML provides pure-Python distributed utilities for data, pipeline, and hybrid parallelism without torch.distributed.

## Process group
```python
from pysml.ddp import init_process_group, get_rank, get_world_size

init_process_group(rank=rank, world_size=world_size, device_type="cuda", device_id=rank)
print(get_rank(), get_world_size())
```

## Data Parallel (DDP)
```python
from pysml.ddp import DDP
from pysml import nn

model = nn.Linear(128, 64).cuda()
model = DDP(model)
# forward/backward as usual; gradients sync in backward
```

## Pipeline Parallel
```python
from pysml.ddp import PipelineParallel, PipelineSchedule
from pysml import nn

stages = [
    nn.Sequential(nn.Linear(64, 128), nn.ReLU()),
    nn.Sequential(nn.Linear(128, 128), nn.ReLU()),
    nn.Sequential(nn.Linear(128, 64)),
]
model = PipelineParallel(
    modules=stages,
    devices=["cuda:0", "cuda:1", "xpu:0"],
    chunks=8,
    schedule=PipelineSchedule.ONE_F_ONE_B,
)
```

## Hybrid Parallel
Combine data and pipeline parallelism:
```python
from pysml.ddp import ParallelConfig, HybridParallel

config = ParallelConfig(
    data_parallel_size=2,
    pipeline_parallel_size=4,
    num_micro_batches=8,
)
model = HybridParallel(stages, config)
```

## Launch helpers
Use `ddp.utils.launch` for simple multi-process launches:
```python
from pysml.ddp.utils import LaunchConfig, launch

def main(rank, world_size):
    init_process_group(rank=rank, world_size=world_size, device_type="cuda", device_id=rank)
    ...  # training loop

cfg = LaunchConfig(world_size=2, master_port=29500)
launch(main, cfg)
```

## Samplers & collectives
- `DistributedSampler` for sharded datasets with optional shuffling/epoch control.
- `all_reduce_dict`, `broadcast_object`, `barrier`, `print_rank0` for coordination.
