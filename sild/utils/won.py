"""Lightweight stand-in for the internal `libwon` utilities used by AdaMix.

Provides the same COLLECTOR / setup_seed / move_to / get_arg_dict interface so
that the repo is self-contained and has no cluster-internal dependencies.
"""
import json
import os
import random

import numpy as np
import torch


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class _Collector:
    """Minimal replacement of libwon's COLLECTOR: an in-memory metrics store
    that can be saved to / loaded from a JSON file."""

    def __init__(self):
        self.cache = {}

    def add(self, key, value):
        self.cache.setdefault(key, []).append(value)

    def add_GPU_MEM(self, *args, **kwargs):
        pass

    def save_all_time(self, *args, **kwargs):
        pass

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.cache, f)

    def load(self, path):
        with open(path, 'r') as f:
            self.cache = json.load(f)
        return self.cache


COLLECTOR = _Collector()


def get_arg_dict(args, keys=None):
    """Convert an argparse namespace to a plain dict (optionally filtered)."""
    d = vars(args)
    if keys is not None:
        d = {k: v for k, v in d.items() if k in keys}
    return d


def move_to(obj, device):
    """Recursively move tensors in a dict / list / tuple to the given device."""
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(move_to(v, device) for v in obj)
    return obj
