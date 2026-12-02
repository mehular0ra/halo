#!/usr/bin/env python3
"""Halo 1.3.0 launcher that registers `clinician_telemed` and exports PYTHONPATH for Ray actors.

Keeps Halo's own `halo/` package unmodified so all project code stays separable under Apache-2.0.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _ensure_pythonpath() -> None:
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if root_str not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([root_str, *parts])


def main() -> None:
    _ensure_pythonpath()

    from halo.entrypoints.script import with_distributed_teardown
    from projects.clinician_agent.env.halo_env import register_clinician_environment
    from scripts.training.grpo.environmental import main as env_main

    register_clinician_environment(override=True)
    with_distributed_teardown(env_main)()


if __name__ == "__main__":
    main()
