# Copyright 2025-2026 NeoteAI Team. All rights reserved.
from importlib import import_module

_MODULES = {
    "load_text_encoder": "utils",
    "load_tokenizer": "utils",
    "load_transformer": "utils",
    "load_vae": "utils",
    "WanVAEStreamingWrapper": "utils",
    "TokenIndex": "rgb_tokens",
    "SemanticIndex": "semantic_cache",
    "SemanticKVCache": "semantic_cache",
}
__all__ = list(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module(f".{_MODULES[name]}", __name__), name)
    globals()[name] = value
    return value
