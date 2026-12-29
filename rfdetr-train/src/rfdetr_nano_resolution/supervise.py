"""Restart a training command after native crashes, resuming from its checkpoint."""

import logging
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)

#: A native crash (SIGSEGV) is returncode -11 from subprocess, or 139 via a shell.
CRASH_CODES = frozenset({-11, 139})


def _mtime(path: Path) -> float | None:
    return path.stat().st_mtime if path.exists() else None


def run_with_restarts(
    run: Callable[[bool], int], checkpoint: Path, max_restarts: int
) -> int:
    """Call ``run(resume)`` until it succeeds; retry native crashes only.

    The first attempt gets ``resume=False``. After a crash, ``run`` is called
    again with ``resume=True``, at most ``max_restarts`` times, and only if this
    launch wrote ``checkpoint``: a file left by an earlier run is never resumed.
    Any other failure is returned immediately. Returns a process exit code
    (0 on success, positive otherwise).
    """
    stale = _mtime(checkpoint)
    attempt = 0
    while True:
        resume = attempt > 0
        logger.info("Training attempt %d (resume=%s)", attempt + 1, resume)
        rc = run(resume)
        if rc == 0:
            return 0
        written = _mtime(checkpoint) not in (None, stale)
        if rc not in CRASH_CODES or attempt >= max_restarts or not written:
            logger.error("Training failed with exit code %d; not retrying", rc)
            return rc if rc > 0 else 1
        attempt += 1
        logger.warning("Crash (exit %d); restart %d/%d", rc, attempt, max_restarts)
