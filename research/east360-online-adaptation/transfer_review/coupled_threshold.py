"""EAST360 chronological replay with separate within-shot and post-shot decisions."""
import argparse
from copy import deepcopy
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logit

import anchored_block_r2 as previous
from current_path import exact_z
from paired_forensics import (ARM, ORDER_HASH, SOURCE_HASH, backbone, classify, contract, data,
                              digest, dump, engine, experiments, pack, windows)
from temporal_depth import flips, report, weighthash


ROOT = Path(__file__).resolve().parent
ALPHA = 0.15
ETA = 0.45
MAIN = 'H_B1_CQT'
PARENT = 'frozen_R'
SHADOW = MAIN + '_source_anchor'
SCOPES = ('frozen', 'scalar', 'affine', 'H', 'H_B1', 'H_B2')
FORKS = ('freeze_weight', 'freeze_both')


@dataclass
class Arm:
    controller: str
    delta: float
    learner: object = None
    reflection: object = None
    bank: dict = field(default_factory=dict)
    eligible: bool = False
    changed: bool = False


@dataclass(frozen=True)
class RevealedShot:
    sid: int
    y: bool


def cqt_feedback(delta, disruptive, alarm, bounds):
    proposal = delta if disruptive else delta + ETA * (int(alarm) - ALPHA)
    updated = float(np.clip(proposal, *bounds))
    return updated, proposal, updated - proposal


def model_receipt(learner, source_hash):
    if learner is None:
        return source_hash
    fingerprint = learner.fingerprint()
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        raise ValueError('expected SHA-256 state fingerprint')
    return fingerprint


def from_risk(parent, risk, delta, cfg):
    b, tau, idx, ref, spread = engine._detect(risk, parent.times, cfg, np.exp(delta))
    return replace(parent, risk_curve=risk, threshold_curve=tau, baseline_curve=b,
                   alarm=idx is not None, alarm_idx=idx,
                   alarm_time=None if idx is None else float(parent.times[idx]),
                   ref_risk=ref, ref_spread=spread, ref_contaminated=ref > cfg.ref_cap,
                   max_risk=float(risk.max()))


def probability(learner, aligned, mask, source_logits):
    z = np.asarray(learner.predict(aligned, mask, source_logits), dtype=float)
    if z.shape != source_logits.shape or not np.isfinite(z).all():
        raise ValueError('learner must return one finite logit per observed endpoint')
    return expit(z)


def receipt(pred, delta, cfg, theta_hash, prefix_n):
    """Seal the actual scores, decision line and first crossing before looking up labels."""
    times = pred.times
    risk = pred.risk_curve
    idx = pred.alarm_idx
    margin = risk - pred.threshold_curve
    old = margin if idx is None else margin[:idx]
    run_ms = None
    if idx is not None:
        end = idx + 1
        while end < len(times) and margin[end] >= 0 and (times[end] - times[end-1])*1000 <= cfg.max_gap_ms + 1e-7:
            end += 1
        run_ms = (times[end-1] - times[idx])*1000 + cfg.sample_ms
    q = float(logit(pred.ref_risk))
    q_used = float(logit(np.clip(pred.ref_risk, cfg.r_floor, cfg.ref_cap)))
    uncapped = q_used + max(delta, cfg.k_spread * pred.ref_spread)
    line = float(np.clip(uncapped, logit(cfg.tau_min), logit(cfg.tau_max)))
    if prefix_n < len(times):
        assert abs(line - logit(pred.threshold_curve[prefix_n])) < 1e-9
    fingerprint = sha256(theta_hash.encode())
    for value in (times, risk, pred.threshold_curve):
        fingerprint.update(value.tobytes())
    prefix_logits = logit(np.clip(risk[:prefix_n], cfg.eps, 1-cfg.eps))
    return dict(delta=delta, q_raw=q, q_anchor=q_used, spread=pred.ref_spread, line=line,
                prefix_logits=prefix_logits.tolist(),
                prefix_n=prefix_n, index=idx, run_ms=run_ms, theta_sha=theta_hash,
                seal=fingerprint.hexdigest(), before_max=None if not len(old) else float(old.max()),
                crossing_margin=None if idx is None else float(margin[idx]),
                startup=idx is not None and idx < prefix_n, at_switch=idx == prefix_n,
                below_source_at_switch=idx == prefix_n and bool(risk[idx] < cfg.source_threshold),
                previous_risk_crosses_new_line=idx == prefix_n and bool(risk[idx-1] >= pred.threshold_curve[idx]),
                switch_risk_change=None if idx != prefix_n else float(risk[idx] - risk[idx-1]),
                hot=pred.ref_contaminated, mad_dominant=cfg.k_spread * pred.ref_spread > delta,
                line_capped=uncapped >= logit(cfg.tau_max), donors=[], picks=[],
                anchor_idx=None, step=None)


def normal_picks(times, parent_margin, own_first):
    chosen = [] if own_first is None else [own_first]
    allowed = np.ones(len(times), bool)
    if chosen:
        allowed &= np.abs(times - times[own_first])*1000 >= 16 - 1e-7
    while len(chosen) < 8:
        if not allowed.any():
            allowed[:] = True
            allowed[chosen] = False
        if not allowed.any():
            raise ValueError('fewer than eight distinct normal-shot endpoints')
        idx = int(np.argmax(np.where(allowed, parent_margin, -np.inf)))
        chosen.append(idx)
        allowed &= np.abs(times - times[idx])*1000 >= 16 - 1e-7
    return np.array(chosen, dtype=int)


def add_witness(prefix, picks, anchor, aligned, mask, z0, disruptive):
    return dict(**prefix, y=disruptive, picks=picks, x=windows(aligned, picks),
                a=windows(mask, picks).astype(bool, copy=False), z0=z0[picks],
                startup=picks < len(prefix['prefix_z0']),
                anchor_pos=None if anchor is None else int(np.flatnonzero(picks == anchor)[0]))


def feedback(arm, name, pred, y, down, sig, cfg, coords, bounds, parent_feedback):
    old = arm.delta
    if name == PARENT:
        new = float(np.log(parent_feedback.after['multiplier']))
        return new, new, 0., parent_feedback.root_cause
    if arm.controller == 'R':
        rec = engine.reflect_and_update(pred, sig['values'], sig['available'], y, down,
                                        arm.reflection, cfg, *coords)
        new = float(np.log(arm.reflection.multiplier))
        return new, new, 0., rec.root_cause
    if arm.controller == 'CQT':
        return (*cqt_feedback(old, y, pred.alarm, bounds), 'disruptive' if y else 'normal')
    return old, old, 0., 'fixed'


def make_arms(src, state, cfg, primary_only):
    from coupled_weights import Learner
    arms = {}
    for controller in ('R', 'CQT', 'fixed'):
        for scope in SCOPES:
            name = f'{scope}_{controller}'
            if primary_only and name not in (PARENT, MAIN):
                continue
            if controller == 'fixed' and scope not in ('frozen', 'H_B1'):
                continue
            learner = None if scope == 'frozen' else Learner(src, scope, cfg)
            arms[name] = Arm(controller, float(np.log(cfg.init_multiplier)), learner,
                             deepcopy(state) if controller == 'R' and name != PARENT else None,
                             eligible=learner is not None)
    return arms


def event_edges(row, pred, source, cfg, delta):
    """Passive source reference on the primary arm's own scores and multiplier."""
    elapsed = (pred.times - pred.times[0])*1000
    line = engine._threshold(np.clip(source.ref_risk, cfg.r_floor, cfg.ref_cap), elapsed,
                             source.ref_spread, cfg, np.exp(delta))
    idx = engine._persistence(pred.risk_curve, line, pred.times, cfg)
    row['first'][SHADOW] = None if idx is None else float(pred.times[idx])
    return logit(np.clip(pred.risk_curve, cfg.eps, 1-cfg.eps)) - logit(line)


def full_shot_stages(issued, learner, mask, z0, new, cfg, eligible, accepted):
    """Mechanism diagnostic on the just-completed shot, never part of the issued score."""
    threshold_only = from_risk(issued, issued.risk_curve, new, cfg)
    after = threshold_only
    if accepted:
        after = from_risk(issued, probability(learner, issued.aligned_features, mask, z0), new, cfg)
    result = []
    for p in (issued, threshold_only, after):
        z = logit(np.clip(p.risk_curve, cfg.eps, 1-cfg.eps))
        line = logit(p.threshold_curve)
        result.append(dict(first=p.alarm_time, q_raw=float(logit(p.ref_risk)), spread=p.ref_spread,
                           final_line=float(line[-1]), peak_z=float(z[eligible].max()),
                           peak_margin=float((z-line)[eligible].max())))
    return result


def step_receipt(step, keep_witnesses):
    """Keep each donor's three decision traces on the primary path and paired
    aggregate diagnostics on the controls. The data used by the optimizer is identical.
    """
    stages = step.pop('stages')
    keys = ('q_raw', 'spread', 'line', 'mean_margin', 'peak_margin')
    step['stage_means'] = {stage:{key:float(np.mean([s[key] for s in donors])) for key in keys}
                           for stage, donors in stages.items()}
    before, after = stages['threshold_only'], stages['after']
    before_z = np.asarray([d['raw'] for d in before])
    after_z = np.asarray([d['raw'] for d in after])
    before_m = np.asarray([d['margin'] for d in before])
    after_m = np.asarray([d['margin'] for d in after])
    old_contrast = before_z - before_z.mean(axis=1, keepdims=True)
    new_contrast = after_z - after_z.mean(axis=1, keepdims=True)
    old_norm, new_norm = np.linalg.norm(old_contrast), np.linalg.norm(new_contrast)
    step['centered_rms_ratio'] = float(new_norm/old_norm) if old_norm else None
    step['centered_cosine'] = (float(np.vdot(new_contrast, old_contrast)/(old_norm*new_norm))
                               if old_norm and new_norm else None)
    step['max_raw_and_margin_shift'] = [float(np.abs(after_z-before_z).max()),
                                        float(np.abs(after_m-before_m).max())]
    if keep_witnesses:
        step['witness_stages'] = [{
            'sid': before['sid'], 'picks': before['picks'],
            'statistics': [[s[key] for key in keys] for s in (before, threshold, after)],
            'first_observed_crossings': [s['first_observed_crossing'] for s in (before, threshold, after)],
            'first_prefix_crossings': [s['first_full_prefix_crossing'] for s in (before, threshold, after)],
        } for before, threshold, after in zip(stages['before'], stages['threshold_only'], stages['after'], strict=True)]
    return step


def lead_transitions(rows, left, right):
    changes = {}
    for row in rows:
        down = row['down']
        if down is None:
            continue
        labels = []
        for name in (left, right):
            first = row['first'][name]
            label = classify(first, down)
            if label == 'TP_timely':
                label = 'near' if round((down-first)*1000, 6) <= 3000 else 'over_3s'
            labels.append(label)
        if labels[0] != labels[1]:
            changes.setdefault('__'.join(labels), []).append(row['shot'])
    return changes


def run(output, primary_only=False):
    sources = {'script': Path(__file__), 'weights_sha256': ROOT/'coupled_weights.py',
               'protocol_sha256': ROOT/'coupled_threshold.md', 'prior_replay': ROOT/'anchored_block_r2.json'}
    run_hashes = {k:digest(p) for k,p in sources.items()}
    torch.set_num_threads(2)
    torch.manual_seed(133)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    ids = data._east360()
    assert sha256(','.join(map(str, ids)).encode()).hexdigest() == ORDER_HASH
    src, checkpoint = backbone.load_source_model()
    cfg = experiments.locked_configs(float(checkpoint['val_threshold_fpr5']))[ARM]
    evidence = contract(cfg)
    assert evidence['source_sha256'] == SOURCE_HASH and cfg.hold_ms == 1
    start_hash = weighthash(src)
    coords = experiments.source_coords(checkpoint, cfg.align_mode)
    parent_state = engine.InterShotState.from_source(*coords, cfg)
    bounds = np.log(cfg.mult_bounds)
    # All branches inherit the real parent input mapping. A learning branch writes
    # only its own threshold, witnesses and weights.
    feedback_cfg = replace(cfg, reflect_align=False)
    arms = make_arms(src, parent_state, cfg, primary_only)
    history = {True: [], False: []}
    rows = []
    for turn, sid in enumerate(ids, 1):
        sig = data.read_signals('EAST', sid)
        t, mask = sig['times'], sig['available']
        captured = []

        def source_risk(values, available):
            p, z = exact_z(src, values, available)
            captured.append(z)
            return p

        parent = engine.run_shot_causal(sid, t, sig['values'], mask, source_risk,
                                        parent_state, cfg, *coords)
        z0, = captured
        aligned = parent.aligned_features
        prefix_idx = np.flatnonzero((t - t[0])*1000 < cfg.ref_ms)
        parent_margin = z0.astype(float) - logit(parent.threshold_curve)
        row = dict(shot=sid, turn=turn, first={}, arms={}, peak={})
        predictions = {}
        margins = {}
        for name, arm in arms.items():
            if name == PARENT:
                assert abs(arm.delta - np.log(parent_state.multiplier)) < 1e-12
                pred = parent
            else:
                if not arm.changed:
                    risk = parent.risk_curve
                elif name == 'freeze_both':
                    risk = predictions['freeze_weight'].risk_curve
                else:
                    risk = probability(arm.learner, aligned, mask, z0)
                pred = from_risk(parent, risk, arm.delta, cfg)
            predictions[name] = pred
            row['first'][name] = pred.alarm_time
            theta = model_receipt(arm.learner, start_hash)
            row['arms'][name] = receipt(pred, arm.delta, cfg, theta, len(prefix_idx))
            if name == MAIN:
                raw_hash = sha256()
                for series in (t, pred.risk_curve, pred.threshold_curve):
                    raw_hash.update(series.tobytes())
                row['arms'][name]['curve_sha256'] = raw_hash.hexdigest()
            if name.startswith('affine_'):
                scale = float(arm.learner.a.detach().exp())
                row['arms'][name]['affine'] = dict(scale=scale, bias=float(arm.learner.b.detach()),
                                                   delta_over_scale=arm.delta/scale, spread_over_scale=pred.ref_spread/scale)
            margins[name] = logit(np.clip(pred.risk_curve, cfg.eps, 1-cfg.eps)) - logit(pred.threshold_curve)
        margins[SHADOW] = event_edges(row, predictions[MAIN], parent, cfg, arms[MAIN].delta)

        # All predictors and the passive shadow have issued before this read.
        y, down = data.read_outcome('EAST', sid)
        row['down'] = down
        eligible = np.round(1000*(down-t), 6) > 30 if y else np.ones(len(t), bool)
        row['peak'] = {name: float(np.max(m[eligible])) for name, m in margins.items()}
        parent_feedback = engine.reflect_and_update(parent, sig['values'], mask, y, down,
                                                     parent_state, cfg, *coords)
        assert parent_feedback.root_cause != 'ALIGNMENT_SHIFT'
        latest = RevealedShot(sid, y)
        history[y].append(latest)
        donor_ids = []
        if turn < len(ids) and all(history.values()):
            for label in (True, False):
                selected, _ = previous.select_donors(history[label], latest, 'age_only',
                                                      turn+1, include_anchor=label == y)
                donor_ids.extend(d.sid for d in selected)
        # The full recorded prefix is shared read-only. Each learning arm has its own
        # witnesses; matching picks can safely reference the same immutable sample.
        prefix = dict(sid=sid, prefix_x=windows(aligned, prefix_idx),
                      prefix_a=windows(mask, prefix_idx).astype(bool, copy=False), prefix_z0=z0[prefix_idx])
        samples = {}
        if y:
            dis_picks, has_anchor, anchor_idx, _ = previous.pick_disruptive(
                t, down, parent_margin, parent.alarm_idx)
        for name, arm in arms.items():
            pred = predictions[name]
            rec = row['arms'][name]
            new, proposal, residual, reason = feedback(arm, name, pred, y, down, sig, feedback_cfg,
                                                       coords, bounds, parent_feedback)
            old = arm.delta
            arm.delta = new
            rec.update(delta_next=new, proposal=proposal, residual=residual, feedback=reason)
            if arm.eligible:
                picks = dis_picks if y else normal_picks(t, parent_margin, pred.alarm_idx)
                anchor = anchor_idx if y and has_anchor else None
                key = tuple(picks)
                if key not in samples:
                    samples[key] = add_witness(prefix, picks, anchor, aligned, mask, z0, y)
                arm.bank[sid] = samples[key]
                rec.update(picks=picks.tolist(), anchor_idx=anchor, donors=donor_ids)
                if donor_ids:
                    batch = [arm.bank[i] for i in donor_ids]
                    rec['step'] = step_receipt(arm.learner.update(batch, old, new), name == MAIN)
                    arm.changed |= bool(rec['step']['accepted'])
                    if arm.learner.net is not None:
                        rec['step']['head_norm'] = float(arm.learner.net.risk_head.weight.detach().norm())
            if name == MAIN:
                rec['full_shot_stages'] = full_shot_stages(
                    pred, arm.learner, mask, z0, new, cfg, eligible,
                    rec['step'] is not None and rec['step']['accepted'])
            rec['next_theta_sha'] = model_receipt(arm.learner, start_hash)
        if turn == 270:
            clone = deepcopy(arms[MAIN].learner)
            for name, controller in zip(FORKS, ('CQT', 'fixed'), strict=True):
                arms[name] = Arm(controller, arms[MAIN].delta, clone, changed=arms[MAIN].changed)
        rows.append(row)
        if turn == 1 or turn % 30 == 0:
            print(f'{turn}/360 shots sealed', flush=True)

    ref = json.loads((ROOT / 'temporal_depth.json').read_text())
    assert all((r['shot'], r['down'], r['first'][PARENT]) == (q['shot'], q['down'], q['first']['parent'])
               for r, q in zip(rows, ref['ledger'], strict=True))
    forensic_rows = json.loads((ROOT / 'paired_forensics.json').read_text())['rows']
    for row, expected in zip(rows, forensic_rows, strict=True):
        assert row['shot'] == expected['shot'] and row['first'][PARENT] == expected['first']
        assert abs(expit(row['arms'][PARENT]['q_raw']) - expected['ref_risk']) < 1e-8
        assert abs(row['arms'][PARENT]['line'] - expected['post_line']) < 1e-8
    state_reference = json.loads((ROOT / 'intershot360.json').read_text())['checkpoint_states']['360']['old_joint']
    assert pack(parent_state) == state_reference and weighthash(src) == start_hash
    names = list(rows[0]['first'])
    all360 = report(rows, names)
    metrics = {
        name: np.array([s['counts']['TP_timely'], sum(s['timely_lead_bins'][:2]), s['counts']['FP']])
        for name, s in all360.items()
    }
    timely, near, fp = metrics[MAIN]
    contrasts = {}
    for comparator in ('R', 'fixed'):
        other = 'H_B1_' + comparator
        if other in metrics:
            contrasts['CQT_minus_'+comparator] = ((metrics[MAIN] - metrics['frozen_CQT']) -
                                                   (metrics[other] - metrics['frozen_'+comparator])).tolist()
    pairs = [(PARENT, n) for n in names if n != PARENT]
    for other in ('frozen_CQT', 'H_B1_fixed', 'H_B1_R', 'H_CQT', 'scalar_CQT', 'affine_CQT', 'H_B2_CQT', SHADOW):
        if other in names:
            pairs.append((other, MAIN))
    assert run_hashes == {k:digest(p) for k,p in sources.items()}, 'source or protocol changed during replay'
    result = dict(order=ORDER_HASH, contract=evidence, **run_hashes, alpha=ALPHA, eta=ETA,
                  main=MAIN, all360=all360, passed=bool(timely > 135 and near > 120 and fp <= 35),
                  interactions_T_U_F=contrasts,
                  blocks=[report(rows[i:i+90], names) for i in range(0,360,90)],
                  suffix=report(rows[270:], [MAIN, PARENT, *FORKS]),
                  paired={a+'__'+b:flips(rows,a,b) for a,b in pairs},
                  lead_transitions={a+'__'+b:lead_transitions(rows,a,b) for a,b in pairs if b == MAIN},
                  audit={n:a.learner.audit() for n,a in arms.items() if a.eligible}, ledger=rows)
    full_path = ROOT/'coupled_threshold.json'
    if primary_only and full_path.is_file():
        prior = json.loads(full_path.read_text())
        for key in ('order', 'script', 'weights_sha256', 'protocol_sha256', 'contract'):
            assert result[key] == prior[key], f'isolation reference differs on {key}'
        # Round-trip the generated evidence through the same JSON serializer to
        # compare arrays and NumPy scalars as stored by the full run.
        for single, full in zip(rows, prior['ledger'], strict=True):
            assert single['shot'] == full['shot']
            a = single['arms'][MAIN]
            assert json.loads(json.dumps(a, default=lambda x: x.tolist())) == full['arms'][MAIN]
            assert all(v == full['first'][n] for n, v in single['first'].items())
        result['isolation_against_sha256'] = digest(full_path)
        print('All 360 primary receipts and full update records matched in isolation.', flush=True)
    dump(output, result)
    print('Parent 360 first alarms and final state matched. Saved', output, flush=True)


def preflight():
    cfg = engine.EngineConfig()
    bounds = np.log(cfg.mult_bounds)
    first = delta = np.log(100.)
    residual = 0.
    n = fp = 0
    for label, alarm in [(False,True)]*90 + [(True,True)]*3 + [(False,False)]*200:
        delta, _, c = cqt_feedback(delta, label, alarm, bounds)
        residual += c
        n += int(not label)
        fp += int(not label and alarm)
        assert abs(fp - (ALPHA*n + (delta-first-residual)/ETA)) < 1e-9
    t = np.array([0., .099, .100, .101, .2])
    p = np.array([.1,.2,.5,.95,.2])
    for end in range(1, len(t)):
        full = engine._detect(p,t,cfg,100)
        short = engine._detect(p[:end],t[:end],cfg,100)
        assert np.array_equal(full[1][:end],short[1])
        assert short[2] == (full[2] if full[2] is not None and full[2] < end else None)
    # The post-reference controller cannot undo a startup crossing; a hot
    # reference can also suppress a later high probability without any alarm.
    for multiplier in cfg.mult_bounds:
        alarm = engine._detect(np.array([.91, .1, .1, .1, .1]), t, cfg, multiplier)[2]
        assert alarm == 0
    hot = np.array([.4, .4, .95, .95, .95])
    assert engine._detect(hot,t,cfg,100)[2] is None
    source_ref_line = engine._threshold(.01, 1000*t, .05, cfg, 100)
    assert engine._persistence(hot, source_ref_line, t, cfg) == 2
    for idx in (None, 0, 7):
        picks = normal_picks(np.arange(10)*.001, np.zeros(10), idx)
        assert len(set(picks)) == 8 and (idx is None or idx in picks)
    print('Controller projections, truncated prefixes and independent witnesses passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary-only', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    preflight()
    if not args.preflight:
        if args.primary_only and (args.output is None or args.output.resolve() == ROOT/'coupled_threshold.json'):
            parser.error('provide a separate output file for isolation verification')
        run(args.output or ROOT/'coupled_threshold.json', args.primary_only)
