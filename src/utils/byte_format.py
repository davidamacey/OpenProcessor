"""A byte count in words, the one formatter the API responses and the scripts share."""

from __future__ import annotations


_UNITS = ('B', 'KB', 'MB', 'GB', 'TB')


def format_bytes(size_bytes: int) -> str:
    """``1536`` becomes ``'1.5 KB'``; steps of 1024, one decimal."""
    size = float(size_bytes)
    for unit in _UNITS:
        if abs(size) < 1024.0:
            return f'{size:.1f} {unit}'
        size /= 1024.0
    return f'{size:.1f} PB'
