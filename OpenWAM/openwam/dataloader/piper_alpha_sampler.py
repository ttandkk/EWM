"""Use EWM's per-task sampling with the flat window indices of the Piper RGB reader."""
from itertools import pairwise

from torch.utils.data import DataLoader

from openwam.dataloader.ewm_piper_multitask import BalancedPiperBatchSampler
from openwam.train.utils.seeding import dataloader_worker_init_fn, make_dataloader_generator


class BalancedAlphaWindows(BalancedPiperBatchSampler):
    def __init__(self, dataset, batch_size, *, num_processes, seed):
        # The RGB reader appends all episodes of one task before the next.
        task_ends = {}
        for episode, end in zip(dataset.episodes, dataset.ends):
            task_ends[episode[0]] = end
        bounds = (0, *task_ends.values())
        self.offsets = bounds[:-1]
        super().__init__([end - start for start, end in pairwise(bounds)], batch_size,
                         num_processes=num_processes, seed=seed)

    def __len__(self):
        return super().__len__() * self.batch_size

    def __iter__(self):
        # DataLoader reassembles these as rank-sized batches. Accelerate takes
        # adjacent whole batches for the two ranks; DeepSpeed can read batch_size.
        for batch in super().__iter__():
            for task, window in batch:
                yield self.offsets[task] + window


def build_balanced_loader(trainer, batch_size):
    if trainer.accelerator.split_batches:
        raise ValueError("EWM task balancing requires whole-batch sharding across ranks")
    sampler = BalancedAlphaWindows(trainer.dataset, batch_size,
                                   num_processes=trainer.accelerator.num_processes,
                                   seed=trainer.cfg.project.seed)
    return DataLoader(trainer.dataset, batch_size=batch_size, sampler=sampler,
                      num_workers=trainer.cfg.training.dataset_num_workers, pin_memory=True,
                      collate_fn=list, worker_init_fn=dataloader_worker_init_fn,
                      generator=make_dataloader_generator(trainer.cfg.project.seed, rank=trainer._rank))
