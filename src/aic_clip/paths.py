from __future__ import annotations

import os
from pathlib import Path


PRIVATE_ROOT_ENV = "AIC_PRIVATE_ROOT"


def private_root() -> Path:
    """Return the local, non-versioned competition workspace root."""
    value = os.environ.get(PRIVATE_ROOT_ENV)
    if not value:
        raise RuntimeError(
            f"{PRIVATE_ROOT_ENV} is not set. Point it to the local private workspace "
            "that contains data/, models/, and artifacts/."
        )
    return Path(value).expanduser().resolve()


def private_path(*parts: str) -> Path:
    return private_root().joinpath(*parts)


def resolve_private_path(value: str | Path) -> Path:
    """Expand environment variables in a configured path and reject leftovers."""
    raw = str(value)
    expanded = os.path.expandvars(raw)
    if "$" in expanded or "%AIC_" in expanded:
        raise RuntimeError(f"Unresolved environment variable in path: {raw}")
    return Path(expanded).expanduser()
