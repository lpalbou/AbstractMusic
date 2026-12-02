"""Shared verbose flag for user-facing prints.
Defaults off. Toggle via `set_verbose(True)`. AbstractMusic change: the SAT_VERBOSE environment
variable is no longer read (settings are never read from the environment).
Warnings and errors should continue to use plain `print()` — `vprint()` is only
for informational/progress messages that are noisy at default verbosity.
"""

VERBOSE = False


def set_verbose(v: bool):
    global VERBOSE
    VERBOSE = bool(v)


def vprint(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)
