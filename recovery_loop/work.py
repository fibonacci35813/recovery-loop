"""Many small jobs at once, on all processor cores."""
from __future__ import annotations

import multiprocessing as mp
import os

CORES = int(os.environ.get("RECOVERY_CORES", 0)) or None        # None: all


def cores():
    return CORES or max(1, os.cpu_count() or 1)


def threads():
    """threads for training: all cores, or one if several repeats run at the same time"""
    return 1 if mp.current_process().daemon else cores()


def _quiet():
    import torch
    torch.set_num_threads(1)


def each(f, items, chunk=1):
    """[f(x) for x in items], in the same order, spread over the cores"""
    items = list(items)
    if cores() == 1 or len(items) < 2 or mp.current_process().daemon:
        _quiet()
        return [f(x) for x in items]
    with mp.get_context("spawn").Pool(min(cores(), len(items)), initializer=_quiet) as p:
        return p.map(f, items, chunksize=chunk)
