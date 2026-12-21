"""Distributed runtime helpers."""

import os


def current_rank() -> int:
    """Return the distributed process rank from environment variables.

    Returns:
        int: Rank parsed from ``RANK`` or ``LOCAL_RANK``; 0 when unset.
    """
    raw_rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
    try:
        return int(raw_rank)
    except ValueError:
        return 0


def is_main_process() -> bool:
    """Return whether the current process is rank 0.

    Returns:
        bool: True when the current process is the main process.
    """
    return current_rank() == 0
