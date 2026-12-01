"""Read-only WP2 access and an explicit dev421 data gate."""
import importlib.util
import json
import sys
from hashlib import sha256
from pathlib import Path

TRACK = Path(__file__).resolve().parent
SHARED = TRACK.parents[1]
EXPECTED = "3495cf27a8ec6c8aabf1e7a3427d1f781c4def0febd862faaa9444b4523ddf88"
sys.dont_write_bytecode = True


def load(name):
    qualified = f"track3_wp2_{name}"
    if qualified in sys.modules:
        return sys.modules[qualified]
    # The shared files support top-level imports, all bound to their original files.
    if str(SHARED) not in sys.path:
        sys.path.insert(0, str(SHARED))
    spec = importlib.util.spec_from_file_location(qualified, SHARED / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    spec.loader.exec_module(module)
    return module


f = load("features")
train = load("train")
reference = load("shared").reference
data = f.data


def members():
    manifest = json.loads((SHARED / "wp1_protocol.json").read_text())
    ids = manifest["memberships"]["dev_cohort"]["members"]
    actual = sha256(",".join(map(str, sorted(ids))).encode()).hexdigest()
    if len(ids) != 421 or ids != sorted(set(ids)) or actual != EXPECTED:
        raise ValueError("approved dev421 manifest differs")
    return ids


class DataGate:
    """Selection code cannot open later dev shots, even by accident."""

    def __init__(self, phase="prefix"):
        self.ids = members()
        self.allowed = set(self.ids[:210] if phase == "prefix" else self.ids)
        self.signal_reads = []
        self.outcome_reads = []

    def signals(self, sid):
        if sid not in self.allowed:
            raise ValueError("signal outside the authorized phase")
        self.signal_reads.append(sid)
        return f.read("EAST", sid)

    def outcome(self, sid):
        if sid not in self.allowed:
            raise ValueError("outcome outside the authorized phase")
        self.outcome_reads.append(sid)
        return data.read_outcome("EAST", sid)[1]


def write_json(name, value):
    (TRACK / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()
