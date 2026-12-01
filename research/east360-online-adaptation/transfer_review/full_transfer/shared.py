"""Read-only access to the established reader and seven-channel implementation."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent / "source_retrain"
spec = importlib.util.spec_from_file_location("full_transfer_reference", BASELINE / "model.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
data = reference.data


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
