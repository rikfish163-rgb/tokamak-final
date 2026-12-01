"""Frozen WP3 replay. Only this directory is writable; each stream is a process."""
import os
import sys

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import argparse
import gzip
import json
import platform
import subprocess
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
R2 = BASE / "round2/r2_threshold"
sys.path.insert(0, str(R2))
import engine as established
import run_experiment as r2
from threshold import SENTINEL, mask

ARMS = (
    "old7_orig", "old7_exp_decay_a008", "old7_exp_decay_a005",
    "frozen17_source_a008", "frozen17_source_a005",
    "cand17_exp_decay_a008", "cand17_exp_decay_a005",
)
ALPHAS = {"a008": .08, "a005": .05}
STREAM_COUNTS = {"S1": 2172, "S2": 2593, "S3": 2953, "S4": 723}


def safe(value):
    return r2.json_safe(value)


def encoded(value):
    return json.dumps(safe(value), sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode() + b"\n"


def write_json(path, value):
    path.write_bytes(encoded(value))


def digest(path):
    return r2.digest(Path(path))


def memberships():
    groups = json.loads((BASE / "wp1_protocol.json").read_text())["memberships"]
    dev = groups["dev_cohort"]["members"]
    ext = groups["extension2593"]["members"]
    all_ids = groups["all2953"]["members"]
    test = groups["test723"]["members"]
    streams = {"S1": sorted(set(ext) - set(dev)), "S2": ext,
               "S3": all_ids, "S4": test}
    for name, ids in streams.items():
        assert len(ids) == STREAM_COUNTS[name] and ids == sorted(set(ids))
    assert set(streams["S1"]) == set(groups["extension_remaining"]["members"])
    assert set(streams["S1"]) <= set(ext)
    assert set(test) <= set(all_ids)
    assert not set(dev) & set(test)
    return streams


class OriginalOld(established.OldEngine):
    """Original per_shot uses its original calibration, correction and sampler."""
    def lock(self):
        return {"line": established.reference.cutoff(
            self.bundle["peaks"]["relative"], self.history.peaks),
            "n_normal": len(self.history.peaks), "original_alpha": .15}

    def reveal(self, times, scores, payload, down, line, first):
        rank = self.rank + 1
        inputs, phi, present, after = payload
        kind, _ = established.reference.classify(first, down, 30.)
        self.weights, _ = established.reference.correct_after_shot(
            self.weights, phi, times, scores, line, kind, down)
        self.history.update(inputs, times, down, kind, scores, first, rank)
        if down is None:
            self.history.peaks.append(float(scores.max()))
        self.prefixes.append(present)
        self.before = after
        self.rank = rank


class FrozenTrack(established.TrackEngine):
    def reveal(self, times, scores, payload, down):
        rank = self.rank + 1
        for cal in self.cal.values():
            cal.reveal(rank, float(scores.max()), down)
        self.prefixes.append(payload[1])
        self.rank = rank


def source_setup():
    # This reads only frozen source weights and J-TEXT val160, never EAST state.
    bundle, old, peaks, old_peaks, _ = r2.source_setup()
    return bundle, old, peaks, old_peaks


def new_engines(setup):
    bundle, old, peaks, old_peaks = setup
    return {
        "cand17": established.TrackEngine(bundle, peaks, ["exp_decay"]),
        "frozen17": FrozenTrack(bundle, peaks, ["exp_decay"]),
        "old7_orig": OriginalOld(old, old_peaks, "exp_decay", .15),
        **{f"old7_exp_decay_{suffix}": established.OldEngine(
            old, old_peaks, "exp_decay", alpha) for suffix, alpha in ALPHAS.items()},
    }


def issue(engines, t, x):
    pending = {}
    for name, engine in engines.items():
        time, scores, payload = engine.issue(t, x)
        if name in ("cand17", "frozen17"):
            for suffix, alpha in ALPHAS.items():
                arm = (f"cand17_exp_decay_{suffix}" if name == "cand17"
                       else f"frozen17_source_{suffix}")
                locked = engine.cal["exp_decay"].lock(engine.rank + 1, alpha)
                record = established.receipt(time, scores, locked)
                record["fit_to_rank"] = engine.target.version
                pending[arm] = record, time, scores, payload
        else:
            locked = (engine.lock() if name == "old7_orig"
                      else engine.cal.lock(engine.rank + 1, engine.alpha))
            record = established.receipt(time, scores, locked)
            record["fit_to_rank"] = engine.history.version
            pending[name] = record, time, scores, payload
    assert set(pending) == set(ARMS)
    return pending


def reveal(engines, pending, down):
    training = {}
    for name, engine in engines.items():
        arm = ("cand17_exp_decay_a008" if name == "cand17" else
               "frozen17_source_a008" if name == "frozen17" else name)
        record, times, scores, payload = pending[arm]
        start = perf_counter()
        if name in ("cand17", "frozen17"):
            engine.reveal(times, scores, payload, down)
        else:
            engine.reveal(times, scores, payload, down, record["line"], record["first"])
        training[name] = perf_counter() - start
    return training


def ip_window(t, x):
    keep = t <= t[0] + .1
    # Raw visible first-window values allow common earlier-alarm pair truncation.
    return {"time": t[keep].tolist(),
            "abs_ip_ka": [float(abs(v) / 1000) if np.isfinite(v) else None
                          for v in x[keep, 0]]}


def ip_before(window, first=None):
    values = [v for t, v in zip(window["time"], window["abs_ip_ka"], strict=True)
              if v is not None and (first is None or t < first)]
    return float(np.median(values)) if values else None


def grade(pending, down, rank, sid, window):
    return {
        arm: {**record, "rank": rank, "shot": sid, "down": down,
              "eligible": float(scores[mask(times, down)].max(initial=SENTINEL)),
              "ip_ka": ip_before(window, record["first"])}
        for arm, (record, times, scores, _) in pending.items()
    }


def verify_freeze():
    frozen = json.loads((ROOT / "WP3_FROZEN.json").read_text())
    changed = [p for p, h in frozen["sha256"].items() if digest(established.data.ROOT / p) != h]
    if changed:
        raise ValueError(f"frozen source changed: {changed}")
    assert frozen["streams"] == membership_records()
    checks = frozen["preflight"]
    assert checks["pytest"]["exit_code"] == checks["ruff"]["exit_code"] == 0
    return frozen


def membership_records():
    return {name: {"members": ids, "count": len(ids),
                   "sha256": sha256(",".join(map(str, ids)).encode()).hexdigest(),
                   "unique": True, "order": "numeric shot ID ascending"}
            for name, ids in memberships().items()}


def preflight():
    if (ROOT / "WP3_FROZEN.json").exists():
        raise FileExistsError("already frozen")
    checks = {}
    for name, cmd in (("pytest", [sys.executable, "-m", "pytest", "-q", "test_wp3.py"]),
                      ("ruff", ["ruff", "check", "."])):
        with (ROOT / f"preflight_{name}.log").open("w") as out:
            result = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                    check=False, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        checks[name] = {"exit_code": result.returncode,
                        "log_sha256": digest(ROOT / f"preflight_{name}.log")}
        print(name, result.returncode, flush=True)
        if result.returncode:
            raise RuntimeError(f"{name} preflight failed")
    paths = set(ROOT.glob("*.py")) | set(BASE.glob("*.py")) | set(R2.glob("*.py"))
    paths |= set(established.TRACK1.glob("*.py"))
    paths |= set((BASE / "tracks/track3_online_decision").glob("*.py"))
    paths |= set((BASE.parent / "source_retrain").glob("*.py"))
    paths |= {Path(established.data.__file__), BASE / "jtext_dual.joblib",
              BASE.parent / "source_retrain/jtext_histogram.joblib",
              BASE / "wp1_protocol.json", BASE / "source_validation.json",
              BASE / "tracks/track3_online_decision/locked_config.json",
              R2 / "FROZEN.json", R2 / "selected_scored.json",
              established.data.ROOT / "shot_list/J-TEXT/AdvancedTime_J-TEXT.json"}
    val = json.loads((R2 / "FROZEN.json").read_text())["source_validation_ids"]
    paths |= {established.data._path("J-TEXT", sid) for sid in val}
    write_json(ROOT / "WP3_FROZEN.json", {
        "sha256": {str(p.relative_to(established.data.ROOT)): digest(p) for p in sorted(paths)},
        "streams": membership_records(), "preflight": checks,
        "seed": 137, "alphas": ALPHAS, "arms": ARMS,
        "established_old_tree_seed": 133,
        "seed_compatibility": "old7 original and Round2 fitter hard-code133; retained "
                              "for exact reproduction. Candidate and bootstrap use137.",
        "initial_state": "J-TEXT source; empty EAST history; no dev421 checkpoint",
        "formal_signals_outcomes_read_before_freeze": False,
        "source_readonly": True,
        "threads": {"OMP_NUM_THREADS": 4, "OPENBLAS_NUM_THREADS": 1},
    })
    for p in ROOT.glob("*.py"):
        p.chmod(0o444)
    print("WP3 FROZEN; formal streams unlocked", flush=True)


def deterministic_gzip(path):
    return gzip.GzipFile(filename="", mode="wb", fileobj=path.open("xb"), mtime=0)


def latency(engines, chosen):
    results = {}
    with threadpool_limits(limits=1):
        for name, engine in engines.items():
            results[name] = []
            for length, sid in chosen:
                t, x = established.f.read("EAST", sid)
                stream = established.Stream(engine)
                line = (engine.cal["exp_decay"].lock(engine.rank + 1, .08)["line"]
                        if name in ("cand17", "frozen17") else engine.lock()["line"]
                        if name == "old7_orig" else
                        engine.cal.lock(engine.rank + 1, engine.alpha)["line"])
                durations, endpoints = [], []
                for time, value in zip(t, x, strict=True):
                    start = perf_counter()
                    score = stream.push(float(time), value)
                    if score is not None:
                        _ = score >= line
                    elapsed = (perf_counter() - start) * 1000
                    durations.append(elapsed)
                    if score is not None:
                        endpoints.append(elapsed)
                def stats(values):
                    return {"p50_ms": float(np.quantile(values, .5)),
                            "p95_ms": float(np.quantile(values, .95)),
                            "max_ms": float(max(values)), "n": len(values)}
                results[name].append({"shot": sid, "raw_samples": length,
                                      "all_samples": stats(durations),
                                      "emitted_endpoints": stats(endpoints)})
    return results


def run_stream(name):
    verify_freeze()
    ids = memberships()[name]
    out = ROOT / name
    out.mkdir(exist_ok=False)
    started = perf_counter()
    with threadpool_limits(limits=1):
        engines = new_engines(source_setup())
        assert all(e.rank == 0 and not e.prefixes for e in engines.values())
        training = {key: [] for key in engines}
        lengths = []
        with deterministic_gzip(out / "issued.jsonl.gz") as receipts, \
                deterministic_gzip(out / "scored.jsonl.gz") as ledger:
            for rank, sid in enumerate(ids, 1):
                t, x = established.f.read("EAST", sid)
                lengths.append((len(t), sid))
                pending = issue(engines, t, x)
                window = ip_window(t, x)
                sealed = encoded({"rank": rank, "shot": sid, "arms": {
                    arm: pending[arm][0] for arm in ARMS}, "ip_window": window})
                receipts.write(sealed)
                receipts.flush()
                # Outcome is read only after all seven arm receipts are sealed.
                down = established.data.read_outcome("EAST", sid)[1]
                ledger.write(encoded({"rank": rank, "shot": sid, "down": down,
                                      "ip_window": window,
                                      "receipt_sha256": sha256(sealed).hexdigest(),
                                      "arms": grade(pending, down, rank, sid, window)}))
                for key, seconds in reveal(engines, pending, down).items():
                    training[key].append(seconds)
                if rank % 100 == 0 or rank == len(ids):
                    print(f"{name} sealed {rank}/{len(ids)} "
                          f"wall={perf_counter() - started:.1f}s", flush=True)
        replay_wall = perf_counter() - started
        write_json(out / "timing.json", {
            "wall_seconds": replay_wall,
            "postshot_seconds": {k: {"total": float(sum(v)), "per_shot": v}
                                 for k, v in training.items()},
            "latency": latency(engines, [min(lengths), max(lengths)]),
            "latency_state_rank": len(ids), "latency_threads": 1,
            "latency_excludes": "HDF5 I/O, per-shot lock and postshot fitting",
            "latency_includes": "ingestion, features, source/target, sustain, threshold",
            "hardware": {"machine": platform.machine(), "cpu": cpu_name(),
                         "logical_cpus": os.cpu_count()},
            "environment": {"OMP_NUM_THREADS": 4, "OPENBLAS_NUM_THREADS": 1,
                            "threadpool_limits": 1, "seed": 137},
        })
    verify_freeze()
    write_json(out / "SEALED.json", {
        "stream": name, "count": len(ids), "members": ids,
        "sha256": {p.name: digest(p) for p in sorted(out.glob("*.gz"))},
        "frozen_sha256": digest(ROOT / "WP3_FROZEN.json"),
    })
    print(f"{name} SEALED", flush=True)


def cpu_name():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--stream", choices=STREAM_COUNTS)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        preflight()
    elif args.stream:
        run_stream(args.stream)
    elif args.all:
        verify_freeze()
        processes = []
        for name in STREAM_COUNTS:
            log = (ROOT / f"{name}_run.log").open("x")
            proc = subprocess.Popen([sys.executable, __file__, "--stream", name],
                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            processes.append((name, proc, log))
        failed = []
        for name, proc, log in processes:
            if proc.wait():
                failed.append(name)
            log.close()
        if failed:
            raise RuntimeError(f"streams failed: {failed}")
    else:
        parser.error("choose --preflight, --stream or --all")


if __name__ == "__main__":
    main()
