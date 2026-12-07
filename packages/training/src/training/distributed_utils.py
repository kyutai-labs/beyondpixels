import os
from datetime import timedelta

import torch
from pydantic import BaseModel


class DistributedSettings(BaseModel):
    device: int
    rank: int
    world_size: int

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def get_distributed_settings() -> DistributedSettings:
    if torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
    else:
        rank = 0
        world_size = 1

    if torch.accelerator.device_count() == 0:
        # CPU-only machine - still useful for tests
        device = 0
    else:
        assert rank < torch.accelerator.device_count() * world_size
        device = rank % torch.accelerator.device_count()

    return DistributedSettings(device=device, rank=rank, world_size=world_size)


def set_up_distributed():
    torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
    backend = torch.distributed.get_default_backend_for_device(
        torch.accelerator.current_accelerator(),  # type: ignore
    )
    # The default NCCL timeout (10 min) is shorter than main-process-only work such
    # as rollout viz or a transient dataloader stall; both can kill 16-GPU runs.
    torch.distributed.init_process_group(
        backend,
        device_id=int(os.environ["LOCAL_RANK"]),
        timeout=timedelta(minutes=45),
    )

    return get_distributed_settings()
