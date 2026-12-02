import torch
import os

torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
torch._dynamo.config.suppress_errors = True

import functools

# torch.compile is off unless the owning backend turns it on (its `torch_compile` config field,
# through set_torch_compile). AbstractMusic change: this was read from the ENABLE_TORCH_COMPILE
# environment variable at import time; settings are never read from the environment. The flag is
# read at call time, so it can be set after this module is imported.
_TORCH_COMPILE = False


def set_torch_compile(enabled: bool) -> None:
    global _TORCH_COMPILE
    _TORCH_COMPILE = bool(enabled)


def torch_compile_enabled() -> bool:
    return _TORCH_COMPILE


def compile(function, *args, **kwargs):
    compiled = []

    @functools.wraps(function)
    def wrapper(*call_args, **call_kwargs):
        if not _TORCH_COMPILE:
            return function(*call_args, **call_kwargs)
        if not compiled:
            try:
                compiled.append(torch.compile(function, *args, **kwargs))
            except RuntimeError:
                compiled.append(function)
        return compiled[0](*call_args, **call_kwargs)

    return wrapper
