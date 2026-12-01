"""Measure the frozen Simple23 on the same decision clock and source-only alarm calibration."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from model import (
    STRIDE,
    classify,
    cutoff,
    first_time,
    source_calibration,
    source_test,
    sustained,
)

from zero_cold_start import backbone, data


@torch.inference_mode()
def logits(net, sig):
    x, m = backbone._windows(sig["values"], sig["available"], net.cfg["window"], "cuda")
    x, m = x[::STRIDE], m[::STRIDE]
    return torch.cat([net(x[i:i + 1024], m[i:i + 1024]) for i in range(0, len(x), 1024)]).cpu().double().numpy()


def run(out, cache=None):
    net, ckpt = backbone.load_source_model()
    splits = data.load_jtext_splits()
    src = {}
    for split in (("val",) if cache is not None else ("val", "test")):
        rows = []
        for sid in splits[split]:
            sig = data.read_signals("J-TEXT", sid)
            z = logits(net, sig)
            _, down = data.read_outcome("J-TEXT", sid)
            rows.append((sid, sig["times"][::STRIDE], z, down))
        src[split] = rows
    ids = sorted(int(p.stem) for p in (data.ROOT / "data/EAST/unified_hdf5").rglob("*.hdf5"))
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=False)
        background, prior = source_calibration(src["val"])
        (cache / "calibration.json").write_text(json.dumps({"background": background, "peaks": prior}))
        for sid in ids:
            sig = data.read_signals("EAST", sid)
            np.save(cache / f"{sid}.npy", logits(net, sig).astype(np.float32))
        return
    peaks = [sustained(z).max() for _, _, z, down in src["val"] if down is None]
    lines = {str(p): cutoff(peaks, alpha=p / 100) for p in (5, 15)}
    ref = {"lines": lines, "test": source_test(src["test"], lines), "val": source_test(src["val"], lines),
           "original_test": {k: ckpt["test220_metrics"][k] for k in ("tp_timely", "fp", "tardy", "miss", "roc_auc")}}
    (out / "old_source.json").write_text(json.dumps(ref, indent=2) + "\n")
    print("Matched source", json.dumps(ref["test"]), flush=True)
    with gzip.open(out / "old_raw_issued.jsonl.gz", "xt") as output:
        for sid in ids:
            sig = data.read_signals("EAST", sid)
            t = sig["times"][::STRIDE]
            z = sustained(logits(net, sig))
            first = first_time(t, z, lines["15"])
            # The target labels enter only the retrospective eligible-peak readout.
            output.write(json.dumps({"shot": sid, "first": first, "peak": float(z.max())}) + "\n")
            output.flush()
            _, down = data.read_outcome("EAST", sid)
            valid = (np.round((down - t) * 1000, 6) > 30.) if down is not None else np.ones(len(t), bool)
            ref.setdefault("east", []).append({"shot": sid, "kind": classify(first, down, 30.)[0],
                                               "eligible": float(z[valid].max(initial=-1e4))})
    with gzip.open(out / "old_raw_scored.jsonl.gz", "xt") as output:
        for row in ref["east"]:
            output.write(json.dumps(row) + "\n")
    print(len(ids), "archived Simple23 shots rescored", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, help="Create a new local logits directory for the mechanism control")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    options = p.parse_args()
    run(options.output, options.cache)
