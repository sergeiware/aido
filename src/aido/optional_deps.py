"""Lazy access to the optional platform integration."""

import os
from importlib import import_module
from types import ModuleType

from aido.aido_config import load_platform_settings


class MissingPlatformError(ImportError):
    """A feature requires the optional platform integration."""


def platform_env_name(suffix: str) -> str:
    """Return the configured environment variable name for a platform setting."""
    return f"{load_platform_settings().env_prefix}_{suffix}"


def platform_env(suffix: str) -> str | None:
    """Read a platform environment variable using the current configuration."""
    return os.environ.get(platform_env_name(suffix))


def require_platform(module: str, *, feature: str) -> ModuleType:
    """Import a relative platform module and preserve failures in its dependencies."""
    package = load_platform_settings().module
    message = (
        f"{feature} requires the optional platform integration package. "
        "Set platform.module in .aido/config.yaml and install that package."
    )
    if package is None:
        raise MissingPlatformError(message)

    qualified = f"{package}.{module}" if module else package
    try:
        return import_module(qualified)
    except ModuleNotFoundError as exc:
        if exc.name is None or not (exc.name == qualified or qualified.startswith(f"{exc.name}.")):
            raise
        raise MissingPlatformError(message) from None
