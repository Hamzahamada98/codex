"""Configuration loading for the ARAC automation toolkit.

Configuration lives in a single YAML file (see config.example.yaml). Any string
value of the form ``${ENV:VAR_NAME}`` is resolved from the environment at load
time, so secrets (API tokens, SMTP credentials, DB passwords) never need to be
committed to the config file itself.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger("arac_automation")

_ENV_PATTERN = re.compile(r"^\$\{ENV:([A-Za-z_][A-Za-z0-9_]*)\}$")


class ConfigError(Exception):
    """Raised when the configuration file is missing or invalid."""


def _resolve_env(value: Any) -> Any:
    if isinstance(value, str):
        match = _ENV_PATTERN.match(value.strip())
        if match:
            var_name = match.group(1)
            resolved = os.environ.get(var_name)
            if resolved is None:
                # Leave unresolved values as None rather than failing the whole
                # config load: a placeholder for a disabled/unused feature
                # (e.g. email credentials when alerts.output.email.enabled is
                # false) should not block tasks that don't need it. Code paths
                # that actually require the value will raise a clear error
                # when they try to use None (e.g. missing SMTP credentials).
                logger.warning(
                    "Environment variable '%s' referenced by the config is not "
                    "set; leaving value unresolved (None).", var_name
                )
                return None
            return resolved
        return value
    if isinstance(value, dict):
        return {k: _resolve_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env(v) for v in value]
    return value


def load_config(path: str | Path) -> dict[str, Any]:
    """Load, validate (lightly) and return the automation configuration."""
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    config = _resolve_env(raw)

    for required_section in ("data_source", "points", "limits", "alerts"):
        if required_section not in config:
            raise ConfigError(
                f"Missing required config section: '{required_section}'"
            )

    return config


def get(config: dict[str, Any], dotted_path: str, default: Any = None) -> Any:
    """Fetch a nested config value using a dotted path, e.g. 'alerts.output.email'."""
    node: Any = config
    for key in dotted_path.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node
