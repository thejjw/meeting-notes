"""Narrow decoded JSON containers without assuming a specific payload schema."""

from __future__ import annotations

from typing import Any, TypeGuard


def is_dict(value: object) -> TypeGuard[dict[str, Any]]:
    """Identify a JSON object; JSON decoders always produce string keys."""
    return isinstance(value, dict)


def is_list(value: object) -> TypeGuard[list[Any]]:
    """Identify a JSON array whose elements may have different types."""
    return isinstance(value, list)
