"""Stable fingerprints and manifests for reproducible model calls."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from typing import Any


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def request_fingerprint(
    *,
    model: str,
    system_prompt: str,
    payload: Any,
    parameters: dict[str, Any],
    endpoint: str | None = None,
) -> str:
    """Hash every input that can change a model response."""
    return sha256_text(
        canonical_json(
            {
                "endpoint": endpoint,
                "model": model,
                "system_prompt": system_prompt,
                "payload": payload,
                "parameters": parameters,
            }
        )
    )


def environment_manifest(packages: tuple[str, ...] = ()) -> dict[str, Any]:
    installed = {}
    for package in packages:
        try:
            installed[package] = version(package)
        except PackageNotFoundError:
            installed[package] = None
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": installed,
    }
