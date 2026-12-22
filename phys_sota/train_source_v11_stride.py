"""Train physical-time-matched J-TEXT source checkpoint (`H=20, stride=2/1/4`) for `PhysTT-WM v11`."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from adaptive_transfer.data_io import load_jtext_splits
from phys_sota.phys_transformer_wm import PhysTTWMConfig, train_phystt_wm_source
from phys_sota.phys_transformer_wm_v11 import (
    DEFAULT_V11_OUT_ROOT,
    resolve_physical_time_overrides,
)
from phys_sota.physics_features import get_tokamak_spec
from phys_sota.run_wm_s2_study import WMDataProvider, save_json


def main() -> None:
    p = argparse.ArgumentParser(description="Train physical-time-matched J-TEXT source checkpoint")
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--horizon-ms", type=int, default=20)
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-ckpt", type=str, default="")
    args = p.parse_args()

    t0 = time.perf_counter()
    s = int(args.stride)
    h = int(args.horizon_ms)
    phys_ov = resolve_physical_time_overrides(stride=s, horizon_ms=h, time_policy="physical_v1")
    valid_wm = set(PhysTTWMConfig.__dataclass_fields__.keys())
    wm_ov = {k: v for k, v in phys_ov.items() if k in valid_wm}
    cfg = PhysTTWMConfig(seed=int(args.seed), device=str(args.device), **wm_ov)
    # Attach time_policy so ALiBi scales by stride/5 during source pretraining
    cfg.time_policy = "physical_v1"  # type: ignore[attr-defined]

    prov = WMDataProvider(use_cache_only=False)
    jt_splits = load_jtext_splits()
    tr_ids = [int(x) for x in jt_splits["train"]]
    va_ids = [int(x) for x in jt_splits["val"]]
    scales = prov.get_source_scales(stride=s, source_device="J-TEXT")
    jt_spec = get_tokamak_spec("J-TEXT")

    print(
        f"=== Training J-TEXT Source WM Checkpoint: H={h}ms stride={s}ms "
        f"(window_len={cfg.window_len}, conv_dilations={cfg.conv_dilations}, "
        f"train={len(tr_ids)}, val={len(va_ids)}, device={args.device}) ===",
        flush=True,
    )
    train_shots = []
    for sid in tr_ids:
        sd = prov.get_phys65("J-TEXT", sid, stride=s, source_scales=scales, device_spec=jt_spec)
        wt = prov.get_wm_targets("J-TEXT", sid, horizon_ms=h, stride=s)
        out = prov.get_outcome("J-TEXT", sid)
        train_shots.append((sd, wt, out))
    val_shots = []
    for sid in va_ids:
        sd = prov.get_phys65("J-TEXT", sid, stride=s, source_scales=scales, device_spec=jt_spec)
        wt = prov.get_wm_targets("J-TEXT", sid, horizon_ms=h, stride=s)
        out = prov.get_outcome("J-TEXT", sid)
        val_shots.append((sd, wt, out))

    print(f"  Loaded {len(train_shots)} train + {len(val_shots)} val shots in {time.perf_counter()-t0:.1f}s", flush=True)
    model, summary = train_phystt_wm_source(
        train_shots,
        config=cfg,
        val_shots=val_shots,
        source_spec=jt_spec,
    )
    ckpt_dir = DEFAULT_V11_OUT_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = Path(args.out_ckpt) if args.out_ckpt else (ckpt_dir / f"phystt_wm_h{h}_s{s}_physv1_jtext.pt")
    model.save(out_ckpt)
    summary["stride"] = s
    summary["horizon_ms"] = h
    summary["time_policy"] = "physical_v1"
    summary["wall_sec"] = float(time.perf_counter() - t0)
    save_json(out_ckpt.with_suffix(".json"), summary)
    print(f"  Saved source checkpoint to {out_ckpt} in {summary['wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
