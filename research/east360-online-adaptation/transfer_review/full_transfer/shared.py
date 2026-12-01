"""Read-only access to the established reader and seven-channel implementation."""
import importlib.util
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent / "source_retrain"
spec = importlib.util.spec_from_file_location("full_transfer_reference", BASELINE / "model.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
data = reference.data


def earlier_than(times, down, lead_ms):
    """Compare acquisition timestamps against an exact decimal lead boundary."""
    times = np.asarray(times, dtype=float)
    if down is None:
        return np.ones_like(times, dtype=bool)
    cutoff = Decimal(str(down)) - Decimal(str(lead_ms)) / 1000
    nearest = float(cutoff)
    # Only timestamps equal to the rounded cutoff need the decimal tie-break.
    if Decimal(str(nearest)) < cutoff:
        return times <= nearest
    return times < nearest


def replay_reference():
    """Load the existing replay without changing its files or global import contract."""
    previous = sys.modules.get("model")
    sys.modules["model"] = reference
    try:
        spec = importlib.util.spec_from_file_location("full_transfer_replay", BASELINE / "replay.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        if previous is None:
            del sys.modules["model"]
        else:
            sys.modules["model"] = previous
