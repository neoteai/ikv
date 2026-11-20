# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
from importlib import import_module

__all__ = ["configs", "distributed", "models"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = import_module(f".{name}", __name__)
    globals()[name] = module
    return module
