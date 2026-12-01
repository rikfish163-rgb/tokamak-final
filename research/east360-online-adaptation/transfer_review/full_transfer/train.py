"""Dual-horizon source training and sealed, shot-ordered dev421 ablations."""
import argparse
import copy
import gzip
import json
from collections import deque
from hashlib import sha256
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

if __package__:
    from . import features as f
    from .protocol import cohorts, describe, membership_hash, ranking
    from .shared import BASELINE, ROOT, data, earlier_than, reference, replay_reference
else:
    import features as f
    from protocol import cohorts, describe, membership_hash, ranking
    from shared import BASELINE, ROOT, data, earlier_than, reference, replay_reference

VARIANTS = ("old7", "last17", "multi17", "multi17_dual_fusion")


def indices(mask, limit=12):
    return reference.sample_indices(mask, limit)


def source_window_ms(advanced_times, shot):
    return max(25., advanced_times.get(shot, 25.))


def sample_masks(t, down, head, horizon_ms):
    background = earlier_than(t, down, horizon_ms)
    if down is None:
        return ~background, background
    timely = earlier_than(t, down, 30)
    positive = (earlier_than(t, down, 0) & ~timely) if head == "late" else timely
    return positive & ~background, background


def sample(x, t, down, head, *, horizon_ms=125., score=None):
    positive, background = sample_masks(t, down, head, horizon_ms)
    neg = indices(background)
    if score is not None and len(neg):
        # All labels are already revealed at this point. Mine only the observed high scores.
        candidates = np.flatnonzero(background)
        hard = candidates[np.argsort(score[candidates], kind="stable")[-4:]]
        neg = np.unique(np.r_[neg, hard])
    pos = indices(positive)
    pick = np.r_[neg, pos]
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    w = np.r_[np.full(len(neg), 1 / max(1, len(neg))),
              np.full(len(pos), 1 / max(1, len(pos)))]
    return x[pick], y, w


def combine(samples):
    x, y, w = (np.concatenate(a) for a in zip(*samples, strict=True))
    if set(y) != {0., 1.}:
        raise ValueError("supervised head lacks either positive or background examples")
    for label in (0, 1):
        mask = y == label
        w[mask] *= .5 * len(y) / w[mask].sum()
    return x, y, w


def fit_tree(samples, seed, source):
    x, y, w = combine(samples)
    tree = HistGradientBoostingClassifier(max_iter=96 if source else 32,
                                         max_leaf_nodes=15 if source else 7,
                                         min_samples_leaf=20, max_bins=63, learning_rate=.1,
                                         l2_regularization=1., early_stopping=False,
                                         random_state=seed)
    return tree.fit(x, y, sample_weight=w)


def window_support(t, down, horizon_ms):
    return {head: bool(sample_masks(t, down, head, horizon_ms)[0].any())
            for head in ("early", "late")}


def source_prepare(seed):
    splits = data.load_jtext_splits()
    advanced_times = data.read_advanced_time("J-TEXT")
    # Confirm the requested text split is exactly the existing canonical split.
    for key, size in (("train", 1353), ("val", 160)):
        path = data.ROOT / f"code/splits/{key}.txt"
        ids = [int(v) for v in path.read_text().split()]
        if ids != splits[key] or len(ids) != size:
            raise ValueError(f"canonical and text {key} split differ")
    prefixes = []
    support = {key: {"total": len(splits[key]), "D": 0, "raw_early_positive_shots": 0,
                         "raw_late_positive_shots": 0, "grid_early_positive_shots": 0,
                         "grid_late_positive_shots": 0, "positive_members_early": [],
                         "positive_members_late": []}
               for key in ("train", "val")}
    valid, sampled = np.zeros(17), []
    npoints = 0
    for split in ("train", "val"):
        for sid in splits[split]:
            t, x = f.read("J-TEXT", sid)
            _, down = data.read_outcome("J-TEXT", sid)
            s = support[split]
            s["D"] += int(down is not None)
            horizon_ms = source_window_ms(advanced_times, sid)
            raw = window_support(t, down, horizon_ms)
            grid = window_support(t[::f.STRIDE], down, horizon_ms)
            for head in ("early", "late"):
                s[f"raw_{head}_positive_shots"] += int(raw[head])
                s[f"grid_{head}_positive_shots"] += int(grid[head])
                if grid[head]:
                    s[f"positive_members_{head}"].append(sid)
            if split == "train":
                prefixes.append(f.prefix(x))
                valid += np.isfinite(x).sum(axis=0)
                npoints += len(x)
                pick = np.linspace(0, len(x) - 1, min(64, len(x)), dtype=int)
                sampled.append(x[pick])
        support[split]["N"] = support[split]["total"] - support[split]["D"]
        support[split]["sha256"] = membership_hash(splits[split])
        print(f"J-TEXT {split}: {json.dumps(support[split])}", flush=True)
    coords = f.coordinates(prefixes)
    batches = {(view, head): [] for view in ("last17", "multi17") for head in ("early", "late")}
    for rank, sid in enumerate(splits["train"], 1):
        t, x = f.read("J-TEXT", sid)
        _, down = data.read_outcome("J-TEXT", sid)
        grid, multi = f.batch(t, x, coords, align=False)
        for view, matrix in (("last17", multi[:, :17]), ("multi17", multi)):
            for head in ("early", "late"):
                batches[view, head].append(
                    sample(matrix, t[grid], down, head,
                           horizon_ms=source_window_ms(advanced_times, sid)))
        if rank % 300 == 0:
            print(f"source features {rank}/1353", flush=True)
    trees = {}
    for key, examples in batches.items():
        started = perf_counter()
        trees[key] = fit_tree(examples, seed, True)
        print(f"source fit {key}: {sum(len(b[1]) for b in examples)} endpoints, "
              f"{perf_counter() - started:.2f}s", flush=True)
    # Compact weights only; no waveform or feature-matrix cache is written.
    bundle = {"coordinates": coords, "trees": trees, "channels": f.CHANNELS, "seed": seed,
                  "split_support": support}
    joblib.dump(bundle, ROOT / "jtext_dual.joblib", compress=3)
    return bundle, {"support": support, "training_examples": {
        ":".join(k): sum(len(b[1]) for b in values) for k, values in batches.items()},
        "source_channel_distribution": {
            "members": "J-TEXT train1353 only", "quantile_method": "up to 64 evenly spaced points per shot",
            "quantiles": reference.quantiles(np.concatenate(sampled), [.1, .5, .9]).tolist(),
            "available_fraction": (valid / npoints).tolist(),
            "coordinates": coords.tolist()}}


def head_scores(bundle, last, multi):
    early_last = bundle["trees"]["last17", "early"].decision_function(last)
    early = bundle["trees"]["multi17", "early"].decision_function(multi)
    late = bundle["trees"]["multi17", "late"].decision_function(multi)
    return {"last17": early_last, "multi17": early, "multi17_dual_fusion": (early + late) / 2}, early, late


def source_validation(bundle, old):
    rows = {name: [] for name in VARIANTS}
    head_data = {key: [] for key in bundle["trees"]}
    source_scores = {key: [] for key in bundle["trees"]}
    diagnostic = []
    advanced_times = data.read_advanced_time("J-TEXT")
    for sid in data.load_jtext_splits()["val"]:
        t, x = f.read("J-TEXT", sid)
        grid, matrix = f.batch(t, x, bundle["coordinates"], align=False)
        old_t, old_x = reference.read("J-TEXT", sid)
        old_grid, parts = reference.windows(old_x)
        assert np.array_equal(t[grid], old_t[old_grid])
        old_matrix = reference.features(parts, old["coordinates"])
        z, _early, _late = head_scores(bundle, matrix[:, :17], matrix)
        z["old7"] = old["tree"].decision_function(old_matrix)
        _, down = data.read_outcome("J-TEXT", sid)
        for name in VARIANTS:
            s = reference.sustained(z[name])
            eligible = earlier_than(t[grid], down, 30)
            rows[name].append({"shot": sid, "down": down, "peak": float(s.max()),
                                   "eligible": float(s[eligible].max(initial=-1e4)),
                                   "t": t[grid], "score": s})
        for key in bundle["trees"]:
            view, head = key
            m = matrix[:, :17] if view == "last17" else matrix
            examples = sample(m, t[grid], down, head, horizon_ms=source_window_ms(advanced_times, sid))
            if len(examples[1]):
                head_data[key].append(examples)
        diagnostic.append(sample(matrix, t[grid], down, "early",
                                 horizon_ms=source_window_ms(advanced_times, sid)))
    summaries, lines = {}, {}
    for name, obs in rows.items():
        truth = [r["down"] is not None for r in obs]
        scores = [r["eligible"] for r in obs]
        thresholds = {}
        metrics = {}
        normals = [r["peak"] for r in obs if r["down"] is None]
        for pct in (5, 8, 10, 15):
            # Source validation only; dev/test never chooses operational thresholds.
            threshold = reference.cutoff(normals, alpha=pct / 100)
            thresholds[str(pct)] = threshold
            metrics[str(pct)] = describe([{"shot": r["shot"], "down": r["down"], "line": threshold,
                                              "first": reference.first_time(r["t"], r["score"], threshold),
                                              "eligible": r["eligible"]} for r in obs])
        summaries[name] = {"timely": ranking(truth, scores), "source_val_fixed_threshold": metrics}
        lines[name] = thresholds
    head_metrics = {}
    for key, examples in head_data.items():
        x, y, w = combine(examples)
        prediction = bundle["trees"][key].decision_function(x)
        source_scores[key] = prediction
        head_metrics[":".join(key)] = {"endpoint_auroc": float(roc_auc_score(y, prediction, sample_weight=w)),
                                          "endpoints": len(y), "positive_endpoints": int(y.sum())}
    dx, dy, dw = combine(diagnostic)
    importance = group_importance(bundle["trees"]["multi17", "early"].decision_function, dx, dy, dw)
    return {"val160": summaries, "heads": head_metrics, "source_val_group_importance": importance}, lines


class TargetHistory:
    """Updates are called only after the shot's score receipt has been sealed."""

    def __init__(self, seed, fusion=False):
        self.seed, self.fusion = seed, fusion
        self.samples = []
        self.tree = None
        self.logistic = None
        self.d = self.n = self.version = 0
        self.mix = 0.

    def issue(self, x, source_score):
        if self.tree is None:
            return source_score.copy()
        target_score = self.tree.decision_function(x)
        if self.fusion:
            fusion_input = np.column_stack([x[:, -2:], target_score])
            target_score = self.logistic.decision_function(np.tanh(fusion_input / 3.))
        return (1 - self.mix) * source_score + self.mix * target_score

    def reveal(self, x, t, down, issued, rank):
        batch = sample(x, t, down, "target", score=issued)
        self.samples.append(batch)
        self.d += int(np.any(batch[1] == 1))
        self.n += int(down is None and len(batch[1]) > 0)
        support = min(self.d, self.n)
        if rank % 16 == 0 and support >= 8:
            self.tree = fit_tree(self.samples, self.seed, False)
            if self.fusion:
                train_x, y, w = combine(self.samples)
                target_score = self.tree.decision_function(train_x)
                # Training uses revealed history only; measured results stay prequential.
                fusion_input = np.column_stack([train_x[:, -2:], target_score])
                self.logistic = LogisticRegression(C=1., max_iter=300, random_state=self.seed)
                self.logistic.fit(np.tanh(fusion_input / 3.), y, sample_weight=w)
            self.version = rank
            self.mix = min(.85, support / (support + 16.))


def group_importance(scorer, x, y, w):
    """Descriptive grouped permutation on a separate frozen-model evaluation set."""
    original = scorer(x)
    auc = float(roc_auc_score(y, original, sample_weight=w))
    rng = np.random.default_rng(137)
    order = rng.permutation(len(x))
    out = {}
    for i, group in enumerate(f.GROUPS):
        moved = x.copy()
        cols = slice(i * 17, (i + 1) * 17)
        moved[:, cols] = moved[order, cols]
        out[group] = auc - float(roc_auc_score(y, scorer(moved), sample_weight=w))
    if x.shape[1] >= 250:
        for name, cols in (("physical_interactions", slice(238, 250)),
                           ("source_dual_logits", slice(250, 252))):
            if cols.start >= x.shape[1]:
                continue
            moved = x.copy()
            moved[:, cols] = moved[order, cols]
            out[name] = auc - float(roc_auc_score(y, scorer(moved), sample_weight=w))
    return {"auc_before_permutation": auc, "auc_drop_by_group": out,
                "note": "diagnostic only; no feature/model selection performed"}


def replay_dev(bundle, old, lines, seed, groups):
    ids = groups["dev_cohort"]
    assert len(ids) == 421 and not set(ids) & set(groups["test723"])
    replay = replay_reference()
    old_history = replay.History()
    old_prefixes = deque(maxlen=128)
    old_before = old["coordinates"]
    old_weights = np.zeros(30)
    prefix_history = deque(maxlen=128)
    target = {name: TargetHistory(seed, name == "multi17_dual_fusion") for name in VARIANTS[1:]}
    rows = {mode: {name: [] for name in VARIANTS} for mode in ("A_frozen_source", "B_postshot_learning")}
    source_coords = bundle["coordinates"]
    diagnostic_snapshot = None
    diagnostic_examples = []
    sampled, valid = [], np.zeros(17)
    npoints = 0
    start = perf_counter()
    snapshot_rank = len(ids) * 3 // 4
    # The last quarter is reserved for diagnostics with a snapshot from earlier shots.
    with gzip.open(ROOT / "dev421_issued.jsonl.gz", "wt") as receipts, gzip.open(
            ROOT / "dev421_scored.jsonl.gz", "wt") as graded:
        for rank, sid in enumerate(ids, 1):
            assert sid not in set(groups["test723"])
            t, raw = f.read("EAST", sid)
            grid, aligned = f.batch(t, raw, source_coords, prefix_history)
            _, unaligned = f.batch(t, raw, source_coords, align=False)
            time = t[grid]
            old_t, old_raw = reference.read("EAST", sid)
            old_grid, parts = reference.windows(old_raw)
            assert np.array_equal(time, old_t[old_grid])
            present = reference.prefix(old_raw)
            old_after = reference.coordinates([*list(old_prefixes)[-127:], present], old["coordinates"])
            old_aligned = reference.aligned_features(grid, parts, old_before, old_after)
            old_raw_matrix = reference.features(parts, old["coordinates"])
            old_aligned_score = old["tree"].decision_function(old_aligned)
            old_input = np.column_stack([old_aligned, old_aligned_score]).astype(np.float32)
            phi = reference.unit_waveforms(old_aligned)
            old_online = old_aligned_score.copy()
            if old_history.tree is not None:
                old_online = (1 - old_history.mix) * old_online + old_history.mix * old_history.tree.decision_function(
                    old_input)
            old_online = reference.relative(old_online, time, old["background"]) + phi @ old_weights
            a_scores, _, _ = head_scores(bundle, unaligned[:, :17], aligned)
            a_scores["old7"] = old["tree"].decision_function(old_raw_matrix)
            aligned_source, early, late = head_scores(bundle, aligned[:, :17], aligned)
            inputs = {"last17": np.column_stack([aligned[:, :17], aligned_source["last17"]]),
                          "multi17": np.column_stack([aligned, early]),
                          "multi17_dual_fusion": np.column_stack([aligned, early, late])}
            b_scores = {name: target[name].issue(inputs[name], aligned_source[name]) for name in VARIANTS[1:]}
            b_scores["old7"] = old_online
            issued = {}
            curves = {}
            for mode, scores in (("A_frozen_source", a_scores), ("B_postshot_learning", b_scores)):
                issued[mode], curves[mode] = {}, {}
                for name in VARIANTS:
                    score = reference.sustained(scores[name])
                    line = reference.cutoff(old["peaks"]["relative"], old_history.peaks) if (
                        mode == "B_postshot_learning" and name == "old7") else lines[name]["8"]
                    first = reference.first_time(time, score, line)
                    fit_to = old_history.version if name == "old7" else target[name].version
                    if mode == "A_frozen_source":
                        fit_to = 0
                    assert fit_to < rank
                    issued[mode][name] = {"first": first, "line": line, "peak": float(score.max()),
                                              "fit_to_rank": fit_to,
                                              "score_sha256": sha256(score.tobytes()).hexdigest()}
                    curves[mode][name] = score
            receipt = json.dumps({"rank": rank, "shot": sid, "arms": issued}, separators=(",", ":"), allow_nan=False)
            receipts.write(receipt + "\n")
            receipts.flush()
            # This is the first access to current-shot ground truth in the EAST loop.
            _, down = data.read_outcome("EAST", sid)
            eligible = earlier_than(time, down, 30)
            record = {"rank": rank, "shot": sid, "down": down,
                          "pre_reveal_sha256": sha256(receipt.encode()).hexdigest(), "arms": {}}
            for mode in rows:
                record["arms"][mode] = {}
                for name in VARIANTS:
                    arm = issued[mode][name]
                    peak = float(curves[mode][name][eligible].max(initial=-1e4))
                    row = {"shot": sid, "down": down, "first": arm["first"], "line": arm["line"], "eligible": peak}
                    rows[mode][name].append(row)
                    record["arms"][mode][name] = row
            # Original parent update is reused verbatim, now on isolated dev421 only.
            arm = issued["B_postshot_learning"]["old7"]
            kind, _ = reference.classify(arm["first"], down, 30.)
            old_weights, _ = reference.correct_after_shot(
                old_weights, phi, time, curves["B_postshot_learning"]["old7"], arm["line"], kind, down)
            if down is None:
                old_history.peaks.append(arm["peak"])
            old_history.update(old_input, time, down, kind, curves["B_postshot_learning"]["old7"],
                               arm["first"], rank)
            for name, history in target.items():
                history.reveal(inputs[name], time, down, curves["B_postshot_learning"][name], rank)
            if rank == snapshot_rank:
                diagnostic_snapshot = copy.deepcopy(target["multi17_dual_fusion"])
            if rank > snapshot_rank:
                diagnostic_examples.append(sample(inputs["multi17_dual_fusion"], time, down, "target"))
            graded.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
            prefix_history.append(f.prefix(raw))
            old_prefixes.append(present)
            old_before = old_after
            valid += np.isfinite(raw).sum(axis=0)
            npoints += len(raw)
            sampled.append(raw[np.linspace(0, len(raw) - 1, min(64, len(raw)), dtype=int)])
            if rank % 50 == 0 or rank == len(ids):
                print(f"dev421 sealed {rank}/421 ({perf_counter() - start:.1f}s)", flush=True)
    summaries = {mode: {name: describe(obs) for name, obs in variants.items()} for mode, variants in rows.items()}
    diagnostics = {}
    for mode, variants in rows.items():
        diagnostics[mode] = {}
        for name, obs in variants.items():
            work = summaries[mode][name]["ranking_raw"]["upper_at_fpr"]
            mistakes = {}
            for pct in ("5", "8", "10"):
                line = work[pct]["threshold"]
                mistakes[pct] = {
                    "FP": [r["shot"] for r in obs if r["down"] is None and r["eligible"] >= line],
                    "missed_timely": [r["shot"] for r in obs if r["down"] is not None and r["eligible"] < line],
                    "near_boundary": [r["shot"] for r in obs if abs(r["eligible"] - line) < .1]}
            quarters = [describe([r for r in obs if r["shot"] in set(ids[ix.start:ix.stop])])
                        for ix in (slice(0, 105), slice(105, 210), slice(210, 315), slice(315, 421))]
            diagnostics[mode][name] = {"posthoc_errors": mistakes, "chronological_quarters": quarters}
    if diagnostic_snapshot.tree is not None:
        x, y, w = combine(diagnostic_examples)
        importance = group_importance(diagnostic_snapshot.tree.decision_function, x, y, w)
        importance.update(model_fit_to_rank=diagnostic_snapshot.version,
                          snapshot_after_rank=snapshot_rank,
                          evaluation_ranks=[snapshot_rank + 1, len(ids)],
                          evaluation="held-out later dev shots; snapshot not refit on these labels")
        diagnostics["target_group_importance"] = importance
    distribution = {"members": "dev421 only", "channels": f.CHANNELS,
                        "quantile_method": "up to 64 evenly spaced points per shot; audit only",
                        "quantiles": reference.quantiles(np.concatenate(sampled), [.1, .5, .9]).tolist(),
                        "available_fraction": (valid / npoints).tolist()}
    return summaries, diagnostics, distribution, target["multi17_dual_fusion"]


def acceptance(summaries):
    out = {}
    for mode, arms in summaries.items():
        base = arms["old7"]["ranking_raw"]
        for name in VARIANTS[1:]:
            new = arms[name]["ranking_raw"]
            auc_delta = new["timely_auroc"] - base["timely_auroc"]
            tpr_delta = new["upper_at_fpr"]["8"]["tpr"] - base["upper_at_fpr"]["8"]["tpr"]
            out[f"{mode}:{name}"] = {"timely_auroc_delta": auc_delta, "tpr_at_fpr8_delta": tpr_delta,
                                         "passes_both": auc_delta >= .03 and tpr_delta >= .10}
    return out


def run(args):
    started = perf_counter()
    groups, _ = cohorts()
    if args.dev == "dev360-minus-test":
        raise ValueError("dev360-minus-test is empty; approved replacement is --dev dev421")
    assert not set(groups["dev_cohort"]) & set(groups["test723"])
    old = joblib.load(BASELINE / "jtext_histogram.joblib")
    if args.reuse_source:
        bundle = joblib.load(ROOT / "jtext_dual.joblib")
        if bundle["seed"] != args.seed or tuple(bundle["channels"]) != f.CHANNELS:
            raise ValueError("source bundle contract changed")
        source_result = json.loads((ROOT / "source_validation.json").read_text())["training"]
    else:
        bundle, source_result = source_prepare(args.seed)
    validation, lines = source_validation(bundle, old)
    (ROOT / "source_validation.json").write_text(json.dumps(
        {"training": source_result, "validation": validation, "source_val_thresholds": lines},
        indent=2, allow_nan=False) + "\n")
    summaries, diagnostics, distribution, final_target = replay_dev(bundle, old, lines, args.seed, groups)
    checkpoint = {key: getattr(final_target, key) for key in
                  ("tree", "logistic", "version", "mix", "seed", "d", "n")}
    joblib.dump(checkpoint, ROOT / "dev421_target.joblib", compress=3)
    source_dist = np.asarray(source_result["source_channel_distribution"]["quantiles"])
    target_dist = np.asarray(distribution["quantiles"])
    distribution["median_EAST_over_JTEXT"] = [
        float(a / b) if b != 0 else None for a, b in zip(target_dist[1], source_dist[1], strict=True)]
    latency = real_model_latency(bundle, final_target, groups["dev_cohort"][0])
    result = {
        "status": "first_version_completed_pending_brain_review", "seed": args.seed,
        "dev_cohort": {"members": groups["dev_cohort"], "sha256": membership_hash(groups["dev_cohort"]),
                        "D": 115, "N": 306, "test723_intersection": 0, "definition": "sorted(TV minus test723)[::4]"},
        "source": source_result, "source_validation": validation, "source_val_thresholds": lines,
        "arms": summaries, "acceptance": acceptance(summaries), "diagnostics": diagnostics,
        "EAST_channel_distribution": distribution, "latency": latency,
        "causal_contract": {"features": len(f.FEATURE_NAMES), "channel_names": f.CHANNELS,
                             "feature_names": f.FEATURE_NAMES, "windows_ms": [8, 32, 128],
                             "source_scaling": "J-TEXT train prefixes only",
                             "target_scaling": "up to 128 earlier completed dev prefixes plus current first32 after arrival",
                             "source_heads": "H=max(25ms, AdvancedTime), default 25ms; "
                                             "early (30,H]ms; late (0,min(30,H)]ms; background >H",
                             "target_head": "(30,125]ms; background >125ms; top4 historical hard negatives",
                             "fit_every_shots": 16, "target_support_min_per_class": 8,
                             "fusion": "tanh(logits/3), three-logit LogisticRegression C=1",
                             "mix": "min(.85, min(D,N)/(min(D,N)+16))",
                             "all_receipts": "sealed/flushed before current HDF5 outcome read",
                             "scoring": "two consecutive stride5 endpoints, min of their scores",
                             "operational_threshold": "source val160 normal maxima 8% quantile; old parent B keeps its original causal cutoff",
                             "comparison": "A freezes model weights; multi17 A still uses unlabeled causal alignment. "
                                        "B old7 reuses original parent per_shot updates; new B targets exclude late positives.",
                             "performance_limits": "upper_at_fpr thresholds are posthoc ranking diagnostics, not deployable thresholds"},
        "governance": "No refinement iteration or WP3 performed; submit first-version diagnostics to Brain.",
        "verification": {"status": "pending final ruff/pytest and ledger checks"},
        "wall_seconds": perf_counter() - started,
        "evidence_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                         for p in (ROOT / "dev421_issued.jsonl.gz", ROOT / "dev421_scored.jsonl.gz",
                                   ROOT / "jtext_dual.joblib", ROOT / "dev421_target.joblib",
                                   BASELINE / "jtext_histogram.joblib")}}
    (ROOT / "wp2_dev_results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["acceptance"], indent=2), flush=True)
    return result


def real_model_latency(bundle, target, sid):
    # A real source pair plus the final target tree and logistic: all work on a single stream.
    t, x = f.read("EAST", sid)
    engine = f.OnlineFeatures(bundle["coordinates"])
    times = []
    warmup = []
    for i, (time, value) in enumerate(zip(t, x, strict=True)):
        start = perf_counter()
        row = engine.push(time, value)
        if row is None:
            continue
        early = bundle["trees"]["multi17", "early"].decision_function(row[None])[0]
        late = bundle["trees"]["multi17", "late"].decision_function(row[None])[0]
        target.issue(np.r_[row, early, late][None], np.array([(early + late) / 2]))
        duration = 1000 * (perf_counter() - start)
        (times if i >= 35 else warmup).append(duration)
    return {"n_steps": len(times), "p50_ms": float(np.quantile(times, .5)),
                "p95_ms": float(np.quantile(times, .95)), "max_ms": float(np.max(times)),
                "prefix_p95_ms": float(np.quantile(warmup, .95)), "thread_limit": 1,
                "shot": sid, "includes": "ingest+250 features+two96-tree source heads+32-tree EAST head+logistic",
                "meets_5ms": float(np.quantile(times, .95)) <= 5.}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["jtext"], default="jtext")
    parser.add_argument("--dev", choices=["dev421", "dev360-minus-test"], default="dev421")
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--reuse-source", action="store_true",
                        help="reuse only the seed-matched source weights, never EAST replay state")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args)
