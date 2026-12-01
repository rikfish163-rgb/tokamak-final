"""Independent CPU audit of coupled_threshold receipts against original EAST360 HDF5.

No training module, model weights, archived labels or non-360 HDF5 are imported.
Scalar receipts verify arithmetic and ledger consistency, not model inference or
cryptographic pre-reveal timing. Optional prefix_logits verify exact median/MAD;
optional risk/threshold arrays also allow complete score-seal verification.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
ORDER = '3fefd51a0a1e16bb82735f59e8b332857eecd1c0d66102e6b4b413371a93ce97'
SOURCE = '45b17a4d56b710c8ba349af53778c175a46112776ed1525dcd508953bb1d51e7'
MAIN, PARENT = 'H_B1_CQT', 'frozen_R'
SHADOW = MAIN + '_source_anchor'
FORKS = ('freeze_weight', 'freeze_both')
SCOPES = ('frozen', 'scalar', 'affine', 'H', 'H_B1', 'H_B2')
KINDS = ('TP_timely', 'TARDY', 'MISS', 'FP', 'TN')
ALPHA, ETA = 0.15, 0.45
LOW, HIGH, INITIAL = np.log(1.2), np.log(5000.), np.log(100.)
EPS, CAP = 1e-6, 0.05 + 1e-5


class VerificationError(ValueError):
    pass


def check(condition, message):
    if not condition:
        raise VerificationError(message)


def finite(value, where):
    check(isinstance(value, (int, float)) and not isinstance(value, bool), where + ': expected number')
    check(np.isfinite(value), where + ': nonfinite number')
    return float(value)


def close(actual, expected, where, tolerance=1e-8):
    check(abs(finite(actual, where) - expected) <= tolerance,
          f'{where}: {actual!r} != {expected!r}')


def hash_value(value, where):
    check(isinstance(value, str) and len(value) == 64 and
          all(c in '0123456789abcdef' for c in value), where + ': invalid SHA256')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def logit(p):
    return float(np.log(p) - np.log1p(-p))


def grade(first, down):
    if down is None:
        return 'TN' if first is None else 'FP'
    if first is None or first > down + 1e-9:
        return 'MISS'
    return 'TP_timely' if round((down - first) * 1000., 6) > 30. else 'TARDY'


def raw_meta(sid):
    path = ROOT.parents[3] / 'data/EAST/unified_hdf5' / str(sid // 100 * 100) / f'{sid}.hdf5'
    with h5py.File(path, 'r') as file:
        flag = float(file['meta/IsDisrupt'][()])
        check(flag in (0., 1.), f'{sid}: nonbinary raw IsDisrupt')
        down = float(file['meta/DownTime'][()]) if flag else None
        if down is not None:
            finite(down, f'{sid}: raw DownTime')
        ip = file['data/ip']
        start = finite(float(ip.attrs['StartTime']), f'{sid}: raw StartTime')
        rate = finite(float(ip.attrs['SampleRate']), f'{sid}: raw SampleRate')
        check(abs(rate - 1000.) <= .5 and len(ip) > 0, f'{sid}: invalid raw sampling')
        n = len(ip)
    times = start + np.arange(n, dtype=np.float64) / rate
    return dict(down=down, times=times, rate=rate,
                prefix_n=int(np.count_nonzero((times - times[0]) * 1000. < 100.)))


def first_index(first, meta, where):
    if first is None:
        return None
    first = finite(first, where)
    times, rate = meta['times'], meta['rate']
    index = (first - times[0]) * rate
    check(-1e-5 <= index <= len(times) - 1 + 1e-5 and
          abs(index - round(index)) < 1e-6, where + ': off raw sampling grid')
    return int(round(index))


def reference(prefix_logits):
    q = np.asarray(prefix_logits, dtype=np.float64)
    check(q.ndim == 1 and len(q) > 0 and np.isfinite(q).all(), 'invalid reference prefix')
    median = float(np.median(q))
    spread = max(float(1.4826 * np.median(np.abs(q - median))), .05)
    return median, spread


def threshold(q_raw, spread, delta):
    anchor = float(np.clip(q_raw, logit(.0001), logit(.45)))
    return float(np.clip(anchor + max(delta, 2. * spread), logit(.0001), logit(.995)))


def detect(risk, times, delta, source_threshold):
    risk, times = np.asarray(risk, dtype=float), np.asarray(times, dtype=float)
    prefix = (times - times[0]) * 1000. < 100.
    clipped = np.clip(risk[prefix], EPS, 1. - EPS)
    q, spread = reference(np.log(clipped) - np.log1p(-clipped))
    line = np.full(len(times), np.exp(-np.logaddexp(0., -threshold(q, spread, delta))))
    line[prefix] = source_threshold
    crossings = np.flatnonzero(risk >= line)
    return line, int(crossings[0]) if len(crossings) else None


def projected(delta, down, first):
    proposal = delta if down is not None else delta + ETA * (int(first is not None) - ALPHA)
    updated = float(np.clip(proposal, LOW, HIGH))
    return updated, proposal, updated - proposal


def choose_donors(class_ids, current, include_current, turn):
    k = min(8, len(class_ids))
    chosen = [current] if include_current else []
    remaining = [sid for sid in class_ids if sid != current]
    n_local = min(4, k) - len(chosen)
    if n_local > 0:
        chosen.extend(remaining[-n_local:][::-1])
    n_global = k - len(chosen)
    if n_global:
        remaining = [sid for sid in class_ids if sid not in chosen]
        if len(remaining) <= n_global:
            chosen.extend(remaining)
        else:
            for j, group in enumerate(np.array_split(np.arange(len(remaining)), n_global)):
                chosen.append(remaining[int(group[(turn + j) % len(group)])])
    return chosen


def verify_picks(rec, first, parent_first, meta, where):
    picks = rec['picks']
    check(rec['anchor_idx'] is None or type(rec['anchor_idx']) is int, where + ': noninteger anchor index')
    times, down = meta['times'], meta['down']
    check(isinstance(picks, list) and len(picks) == len(set(picks)) == 8,
          where + ': expected eight unique witnesses')
    check(all(type(i) is int and 0 <= i < len(times) for i in picks), where + ': invalid witness index')
    if down is not None:
        leads = np.round(1000. * (down - times), 6)
        weak = np.flatnonzero((leads > 30.) & (leads <= 125.))
        check(len(weak) >= 6, where + ': insufficient core positive grid')
        check(picks[:6] == weak[np.linspace(0, len(weak) - 1, 6, dtype=int)].tolist(),
              where + ': changed six fixed weak-window witnesses')
        check(np.all((leads[picks] > 30.) & (leads[picks] <= 3000.)), where + ': ineligible positive witness')
        pi = first_index(parent_first, meta, where + ': parent first')
        anchor = pi if pi is not None and 30. < leads[pi] <= 3000. else None
        check(rec['anchor_idx'] == anchor, where + ': wrong true-parent anchor index')
        check(anchor is None or anchor in picks, where + ': absent true-parent protection point')
        return
    check(rec['anchor_idx'] is None, where + ': normal shot has positive anchor')
    own = first_index(first, meta, where + ': own first')
    if own is not None:
        check(picks[0] == own, where + ': own issued FP must be first witness')
    selected = [] if own is None else [own]
    allowed = np.ones(len(times), dtype=bool)
    for index in selected:
        allowed &= np.abs(times - times[index]) * 1000. >= 16. - 1e-7
    for index in picks[len(selected):]:
        if not allowed.any():
            allowed[:] = True
            allowed[selected] = False
        check(allowed[index], where + ': violated 16 ms witness spacing/fallback')
        selected.append(index)
        allowed &= np.abs(times - times[index]) * 1000. >= 16. - 1e-7


def verify_summary(rows, name, stats, where):
    sub = [row for row in rows if name in row['first']]
    outcomes = [grade(row['first'][name], row['down']) for row in sub]
    counts = Counter(outcomes)
    check(stats['counts'] == {k: counts[k] for k in KINDS}, where + ': incorrect outcome counts')
    d = counts['TP_timely'] + counts['TARDY'] + counts['MISS']
    n = counts['FP'] + counts['TN']
    check(stats['D'] == d and stats['N'] == n, where + ': incorrect class denominators')
    leads = [round(1000. * (row['down'] - row['first'][name]), 6)
             for row, kind in zip(sub, outcomes) if kind == 'TP_timely']
    bins = [sum(x <= 125. for x in leads), sum(125. < x <= 3000. for x in leads), sum(x > 3000. for x in leads)]
    check(stats['timely_lead_bins'] == bins, where + ': incorrect timely lead bins')
    check(stats['pass_percent'] == {str(p): 100 * counts['FP'] < p * n for p in (10, 15, 20)},
          where + ': incorrect strict FP budget percentages')
    if 'posthoc' in stats:
        positive = [finite(row['peak'][name], where + ': positive peak') for row in sub if row['down'] is not None]
        negative = sorted([finite(row['peak'][name], where + ': normal peak') for row in sub if row['down'] is None], reverse=True)
        check(bool(negative), where + ': empty posthoc normal class')
        for pct, result in stats['posthoc'].items():
            cutoff = np.nextafter(negative[(len(negative) * int(pct) - 1) // 100], np.inf)
            check(result == [sum(x >= cutoff for x in positive), sum(x >= cutoff for x in negative)],
                  where + ': incorrect posthoc peak comparison')
    return counts


def flips(rows, left, right):
    result = {k: [] for k in ('gain_D', 'lose_D', 'add_FP', 'drop_FP')}
    for row in rows:
        a, b = (grade(row['first'][name], row['down']) for name in (left, right))
        if (a == 'TP_timely') != (b == 'TP_timely'):
            result['gain_D' if b == 'TP_timely' else 'lose_D'].append(row['shot'])
        if (a == 'FP') != (b == 'FP'):
            result['add_FP' if b == 'FP' else 'drop_FP'].append(row['shot'])
    return result


def load_parent():
    parent = json.loads((ROOT / 'temporal_depth.json').read_text())
    ids = [row['shot'] for row in parent['ledger']]
    check(len(ids) == len(set(ids)) == 360 and ids == sorted(ids), 'parent: wrong 360 membership/order')
    check(parent['order'] == ORDER and sha256(','.join(map(str, ids)).encode()).hexdigest() == ORDER,
          'parent: original order hash changed')
    check(parent['contract']['source_sha256'] == SOURCE, 'parent: source checkpoint changed')
    meta = {sid: raw_meta(sid) for sid in ids}
    check(sum(meta[sid]['down'] is not None for sid in ids) == 180, 'raw: expected 180 disruptive shots')
    for row in parent['ledger']:
        sid = row['shot']
        check(row['down'] == meta[sid]['down'], f'parent {sid}: changed HDF5 outcome')
        first_index(row['first']['parent'], meta[sid], f'parent {sid}')
    counts = verify_summary(parent['ledger'], 'parent', parent['all360']['parent'], 'parent all360')
    check([counts[k] for k in KINDS] == [135, 23, 22, 31, 149], 'parent: original counts changed')
    check(parent['all360']['parent']['timely_lead_bins'] == [45, 75, 15], 'parent: original lead bins changed')
    return parent, ids, meta


def verify_receipt(rec, first, meta, where, cfg):
    index = first_index(first, meta, where + ': first')
    check(rec['index'] is None or type(rec['index']) is int, where + ': noninteger first index')
    check(rec['index'] == index, where + ': first time/index mismatch')
    check(rec['prefix_n'] == meta['prefix_n'], where + ': changed actual <100 ms prefix')
    for key in ('delta', 'delta_next', 'proposal', 'residual', 'q_raw', 'spread', 'line'):
        finite(rec[key], where + ': ' + key)
    check(LOW - 1e-9 <= rec['delta'] <= HIGH + 1e-9, where + ': delta outside box')
    check(LOW - 1e-9 <= rec['delta_next'] <= HIGH + 1e-9, where + ': next delta outside box')
    check(rec['spread'] >= .05 - 1e-9, where + ': MAD spread below floor')
    check(logit(EPS) - 1e-8 <= rec['q_raw'] <= logit(1. - EPS) + 1e-8, where + ': unclipped reference logit')
    close(rec['line'], threshold(rec['q_raw'], rec['spread'], rec['delta']), where + ': post-reference line')
    close(rec['residual'], rec['delta_next'] - rec['proposal'], where + ': projection residual')
    for key in ('theta_sha', 'next_theta_sha', 'seal'):
        hash_value(rec[key], where + ': ' + key)
    if 'q_anchor' in rec:
        close(rec['q_anchor'], float(np.clip(rec['q_raw'], logit(.0001), logit(.45))), where + ': clamped anchor')
    prefix_checked = curve_checked = 0
    if 'prefix_logits' in rec:
        prefix = np.asarray(rec['prefix_logits'], dtype=float)
        check(prefix.shape == (meta['prefix_n'],) and np.isfinite(prefix).all(), where + ': invalid prefix logits')
        check(np.all((prefix >= logit(EPS) - 1e-8) & (prefix <= logit(1. - EPS) + 1e-8)), where + ': prefix logits not clipped')
        q, spread = reference(prefix)
        close(rec['q_raw'], q, where + ': exact even-sample median')
        close(rec['spread'], spread, where + ': exact unclamped-center MAD')
        prefix_checked = 1
    if 'risk' in rec or 'threshold' in rec:
        risk = np.asarray(rec['risk'], dtype=np.float64)
        line = np.asarray(rec['threshold'], dtype=np.float64)
        times = meta['times']
        check(risk.shape == line.shape == times.shape and np.isfinite(risk).all() and np.isfinite(line).all(),
              where + ': invalid complete score arrays')
        check(np.all((risk >= 0.) & (risk <= 1.)), where + ': invalid risk probability')
        q, spread = reference(np.log(np.clip(risk[:meta['prefix_n']], EPS, 1-EPS)) -
                              np.log1p(-np.clip(risk[:meta['prefix_n']], EPS, 1-EPS)))
        close(rec['q_raw'], q, where + ': full-curve reference')
        close(rec['spread'], spread, where + ': full-curve MAD')
        expected = np.full(len(times), np.exp(-np.logaddexp(0., -rec['line'])))
        expected[:meta['prefix_n']] = cfg['source_threshold']
        check(np.allclose(line, expected, rtol=0., atol=2e-15), where + ': full threshold curve mismatch')
        crossings = np.flatnonzero(risk >= line)
        check(index == (int(crossings[0]) if len(crossings) else None), where + ': not actual first crossing')
        h = sha256(rec['theta_sha'].encode())
        for array in (times, risk, line):
            h.update(array.tobytes())
        check(h.hexdigest() == rec['seal'], where + ': score seal mismatch')
        curve_checked = 1
    if index is None:
        check(rec['run_ms'] is None, where + ': no first but nonnull run duration')
    else:
        duration = finite(rec['run_ms'], where + ': run_ms')
        check(cfg['sample_ms'] - 1e-7 <= duration <=
              (meta['times'][-1] - meta['times'][index]) * 1000. + cfg['sample_ms'] + 1e-6,
              where + ': invalid crossing run duration')
    for key, expected in (('startup', index is not None and index < meta['prefix_n']),
                          ('at_switch', index == meta['prefix_n']),
                          ('mad_dominant', 2. * rec['spread'] > rec['delta']),
                          ('line_capped', float(np.clip(rec['q_raw'], logit(.0001), logit(.45))) +
                           max(rec['delta'], 2. * rec['spread']) >= logit(.995))):
        if key in rec:
            check(rec[key] == expected, where + ': incorrect ' + key)
    if 'before_max' in rec:
        if index == 0:
            check(rec['before_max'] is None, where + ': first-sample crossing has earlier margin')
        else:
            check(finite(rec['before_max'], where + ': before_max') < 0., where + ': earlier crossing was ignored')
    if 'crossing_margin' in rec:
        check(rec['crossing_margin'] is None if index is None else
              finite(rec['crossing_margin'], where + ': crossing margin') >= 0., where + ': wrong crossing receipt')
    return prefix_checked, curve_checked


def verify(target, isolation=None):
    j = json.loads(Path(target).read_text())
    parent, ids, meta = load_parent()
    for field, filename in (('script', 'coupled_threshold.py'), ('protocol_sha256', 'coupled_threshold.md'),
                            ('weights_sha256', 'coupled_weights.py'), ('prior_replay', 'anchored_block_r2.json')):
        check(j[field] == digest(ROOT / filename), field + ': stale provenance hash')
    check(j['order'] == ORDER and j['contract'] == parent['contract'], 'changed original order/source/input contract')
    check(j['main'] == MAIN and j['alpha'] == ALPHA and j['eta'] == ETA, 'changed locked main/controller constants')
    rows = j['ledger']
    check([row['shot'] for row in rows] == ids, 'ledger: wrong original 360 order')
    base = set(rows[0]['arms'])
    full = {scope + '_' + controller for scope in SCOPES for controller in ('R', 'CQT')}
    full |= {'frozen_fixed', 'H_B1_fixed'}
    check(base in (full, {PARENT, MAIN}), 'ledger: unexpected main arm roster')
    cfg = j['contract']['config']
    check(cfg['hold_ms'] == 1 and cfg['ref_ms'] == 100 and cfg['min_lead_ms'] == 30 and
          cfg['align_channels'] == [3, 7, 8, 9, 12, 13], 'changed causal input/first-alarm contract')
    classes = {True: [], False: []}
    cumulative = {}
    total = steps = witnesses = prefixes = curves = 0
    for pos, row in enumerate(rows):
        sid, turn = row['shot'], pos + 1
        where = f'turn {turn}, shot {sid}'
        check(type(row['turn']) is int and row['turn'] == turn, where + ': wrong turn')
        check(row['down'] == meta[sid]['down'], where + ': changed raw HDF5 outcome')
        roster = base | (set(FORKS) if turn > 270 else set())
        check(set(row['arms']) == roster and set(row['first']) == roster | {SHADOW}, where + ': wrong active arms/shadow')
        check(row['first'][PARENT] == parent['ledger'][pos]['first']['parent'], where + ': true parent first changed')
        for name, first in row['first'].items():
            first_index(first, meta[sid], where + ': ' + name)
            total += 1
        label = row['down'] is not None
        classes[label].append(sid)
        expected_donors = []
        if turn < 360 and all(classes.values()):
            for group in (True, False):
                expected_donors += choose_donors(classes[group], sid, group == label, turn + 1)
        for name, rec in row['arms'].items():
            arm_where = where + ': ' + name
            npref, ncurve = verify_receipt(rec, row['first'][name], meta[sid], arm_where, cfg)
            prefixes += npref
            curves += ncurve
            frozen = name.startswith('frozen_')
            learning = not frozen and name not in FORKS
            if turn == 1:
                close(rec['delta'], INITIAL, arm_where + ': initial delta')
            elif name in FORKS and turn == 271:
                origin = rows[269]['arms'][MAIN]
                close(rec['delta'], origin['delta_next'], arm_where + ': fork delta clone')
                check(rec['theta_sha'] == origin['next_theta_sha'], arm_where + ': fork post-270 weight clone')
                check(row['first'][name] == row['first'][MAIN], arm_where + ': first cloned shot diverged')
                for key in ('q_raw', 'spread', 'line'):
                    close(rec[key], row['arms'][MAIN][key], arm_where + ': initial fork ' + key)
            else:
                previous = rows[pos - 1]['arms'][name]
                close(rec['delta'], previous['delta_next'], arm_where + ': next-shot delta continuity')
                check(rec['theta_sha'] == previous['next_theta_sha'], arm_where + ': next-shot weight continuity')
            if frozen:
                check(rec['theta_sha'] == rec['next_theta_sha'] == parent['source_parameters'], arm_where + ': source weights changed')
            if name in FORKS:
                check(rec['theta_sha'] == rec['next_theta_sha'] == rows[269]['arms'][MAIN]['next_theta_sha'],
                      arm_where + ': frozen fork weights changed')
                for key in ('q_raw', 'spread'):
                    close(rec[key], row['arms']['freeze_weight'][key], arm_where + ': same fork weights/prefix ' + key)
            if name.endswith('_CQT') or name == 'freeze_weight':
                expected = projected(rec['delta'], row['down'], row['first'][name])
                for key, value in zip(('delta_next', 'proposal', 'residual'), expected):
                    close(rec[key], value, arm_where + ': CQT ' + key)
                if name not in cumulative:
                    cumulative[name] = [rec['delta'], 0, 0, 0.]
                state = cumulative[name]
                state[1] += int(not label)
                state[2] += int(not label and row['first'][name] is not None)
                state[3] += rec['residual']
                close(state[2], ALPHA * state[1] + (rec['delta_next'] - state[0] - state[3]) / ETA,
                      arm_where + ': cumulative projected FP identity', 1e-7)
            elif name.endswith('_fixed') or name == 'freeze_both':
                close(rec['delta_next'], rec['delta'], arm_where + ': fixed delta changed')
                close(rec['proposal'], rec['delta'], arm_where + ': fixed proposal changed')
                close(rec['residual'], 0., arm_where + ': fixed residual')
            else:
                close(rec['proposal'], rec['delta_next'], arm_where + ': R proposal')
                close(rec['residual'], 0., arm_where + ': R residual')
            if learning:
                verify_picks(rec, row['first'][name], row['first'][PARENT], meta[sid], arm_where)
                witnesses += len(rec['picks'])
                check(rec['donors'] == expected_donors, arm_where + ': wrong revealed/class/age donor selection')
                check(len(rec['donors']) == len(set(rec['donors'])), arm_where + ': duplicate donors')
            else:
                check(rec['picks'] == rec['donors'] == [] and rec['anchor_idx'] is None,
                      arm_where + ': passive/frozen arm supplied training witnesses')
            step = rec['step']
            check((step is not None) == bool(learning and expected_donors), arm_where + ': incorrect post-shot step timing')
            if step is not None:
                steps += 1
                check(step['accepted'] in (True, False) and type(step['accepted']) in (bool, int), arm_where + ': invalid acceptance flag')
                before = finite(step['J_before'], arm_where + ': J_before')
                after = finite(step['J_after'], arm_where + ': J_after')
                check(set(step['rms']) == {'margin', 'startup', 'q_raw', 'spread', 'line'}, arm_where + ': missing bounded output coordinates')
                for key, value in step['rms'].items():
                    value = finite(value, arm_where + ': RMS ' + key)
                    check(value >= 0., arm_where + ': negative RMS')
                    if step['accepted']:
                        check(value <= CAP, arm_where + ': accepted RMS exceeds .05 + 1e-5')
                if step['accepted']:
                    check(after <= before - 1e-7, arm_where + ': accepted objective did not improve')
                else:
                    check(rec['next_theta_sha'] == rec['theta_sha'], arm_where + ': rejected update did not roll back weights')
            else:
                check(rec['next_theta_sha'] == rec['theta_sha'], arm_where + ': weights changed without step')
            if 'full_shot_stages' in rec:
                stages = rec['full_shot_stages']
                check(len(stages) == 3 and stages[0]['first'] == row['first'][name], arm_where + ': diagnostic replaced issued first')
                for key in ('q_raw', 'spread'):
                    close(stages[0][key], rec[key], arm_where + ': issued stage ' + key)
                if meta[sid]['prefix_n'] < len(meta[sid]['times']):
                    close(stages[0]['final_line'], rec['line'], arm_where + ': issued diagnostic line')
                for stage in stages:
                    first_index(stage['first'], meta[sid], arm_where + ': diagnostic first')
                if step is None or not step['accepted']:
                    check(stages[1] == stages[2], arm_where + ': diagnostic weight effect without accepted step')
    check(set(j['all360']) == base | {SHADOW}, 'all360: omitted/unexpected arms')
    for name, stats in j['all360'].items():
        verify_summary(rows, name, stats, 'all360 ' + name)
    check(len(j['blocks']) == 4, 'blocks: expected four original 90-shot segments')
    for block, stats_map in enumerate(j['blocks']):
        check(set(stats_map) == base | {SHADOW}, f'block {block + 1}: omitted/unexpected arms')
        for name, stats in stats_map.items():
            verify_summary(rows[block * 90:(block + 1) * 90], name, stats, f'block {block + 1} ' + name)
    check(set(j['suffix']) == {MAIN, PARENT, *FORKS}, 'suffix: missing fork/composition comparison')
    for name, stats in j['suffix'].items():
        verify_summary(rows[270:], name, stats, 'suffix ' + name)
    for edge, result in j['paired'].items():
        left, right = edge.split('__')
        check(left in base | {SHADOW} and right in base | {SHADOW}, 'paired: invalid arm')
        check(result == flips(rows, left, right), 'paired ' + edge + ': incorrect flip IDs')
    for name in (base | {SHADOW}) - {PARENT}:
        check(PARENT + '__' + name in j['paired'], 'paired: missing true-parent comparison ' + name)
    metrics = {name: np.array([stats['counts']['TP_timely'], sum(stats['timely_lead_bins'][:2]), stats['counts']['FP']])
               for name, stats in j['all360'].items()}
    t, u, fp = metrics[MAIN]
    check(j['passed'] == bool(t > 135 and u > 120 and fp <= 35), 'incorrect three-part development target flag')
    for controller in ('R', 'fixed'):
        if 'H_B1_' + controller in metrics:
            expected = ((metrics[MAIN] - metrics['frozen_CQT']) -
                        (metrics['H_B1_' + controller] - metrics['frozen_' + controller])).tolist()
            check(j['interactions_T_U_F']['CQT_minus_' + controller] == expected, 'incorrect weight/controller interaction ' + controller)
    if isolation is not None:
        other = json.loads(Path(isolation).read_text())
        check(other['order'] == ORDER and [r['shot'] for r in other['ledger']] == ids, 'isolation: changed composition')
        for a, b in zip(rows, other['ledger']):
            check(a['first'][MAIN] == b['first'][MAIN] and a['arms'][MAIN] == b['arms'][MAIN],
                  f'isolation {a["shot"]}: primary trajectory depends on spectator arms')
    print(f'Independent CPU ledger audit PASSED: 360 raw HDF5, {total} issued arm-shot firsts, '
          f'{steps} post-shot update receipts, {witnesses} witness indices.')
    print(f'Main timely={t}, near=(30,3000] ms {u}, FP={fp}; development target passed={bool(j["passed"])}.')
    print(f'Exact median/MAD prefixes checked={prefixes}; complete score seals reconstructed={curves}. '
          'This is a scoring/ledger audit, not training or full model replay.')
    return j


class MathTests(unittest.TestCase):
    def test_strict_lead(self):
        self.assertEqual(grade(.970, 1.), 'TARDY')
        self.assertEqual(grade(.969999, 1.), 'TP_timely')
        self.assertEqual(grade(1.000001, 1.), 'MISS')
        self.assertEqual(grade(None, None), 'TN')
        self.assertEqual(grade(0., None), 'FP')

    def test_even_median_and_unclamped_mad(self):
        q, spread = reference([-12., -10., -8., -6.])
        self.assertEqual(q, -9.)
        self.assertAlmostEqual(spread, 1.4826 * 2.)
        q, spread = reference([4., 6., 8., 10.])
        self.assertEqual(q, 7.)
        self.assertAlmostEqual(spread, 1.4826 * 2.)

    def test_spread_floor_and_translation(self):
        self.assertEqual(reference([0., 0.]), (0., .05))
        a, b = reference([-5., -3., -2.]), reference([-2., 0., 1.])
        self.assertEqual(b[0] - a[0], 3.)
        self.assertEqual(a[1], b[1])

    def test_threshold_clips(self):
        self.assertAlmostEqual(threshold(-20., .05, LOW), logit(.0001) + LOW)
        self.assertAlmostEqual(threshold(8., .05, HIGH), logit(.995))
        self.assertAlmostEqual(threshold(-5., 2., LOW), -1.)

    def test_projection_identity_every_prefix(self):
        delta, normal, fp, residual = INITIAL, 0, 0, 0.
        for down, first in [(None, 0.)] * 90 + [(1., 0.)] * 3 + [(None, None)] * 200:
            delta, proposal, r = projected(delta, down, first)
            normal += int(down is None)
            fp += int(down is None and first is not None)
            residual += r
            self.assertAlmostEqual(fp, ALPHA * normal + (delta - INITIAL - residual) / ETA, places=10)
            self.assertAlmostEqual(r, delta - proposal)

    def test_both_projection_faces(self):
        self.assertEqual(projected(LOW, None, None)[0], LOW)
        self.assertGreater(projected(LOW, None, None)[2], 0.)
        self.assertEqual(projected(HIGH, None, 0.)[0], HIGH)
        self.assertLess(projected(HIGH, None, 0.)[2], 0.)
        self.assertEqual(projected(INITIAL, 1., 0.), (INITIAL, INITIAL, 0.))

    def test_donors_current_only_after_reveal(self):
        self.assertEqual(choose_donors([1, 2, 3], 3, True, 4), [3, 2, 1])
        self.assertEqual(choose_donors([1, 2], 3, False, 4), [2, 1])
        result = choose_donors(list(range(1, 30)), 29, True, 30)
        self.assertEqual(result[:4], [29, 28, 27, 26])
        self.assertEqual(len(result), len(set(result)))
        self.assertEqual(len(result), 8)

    def test_raw_time_prefix_boundary(self):
        times = np.array([0., .099, .100, .101])
        self.assertEqual(np.flatnonzero(times * 1000. < 100.).tolist(), [0, 1])

    def test_own_fp_required_and_no_timing_rewrite(self):
        meta = dict(times=np.arange(200) * .001, rate=1000., down=None)
        rec = dict(picks=[7, 23, 39, 55, 71, 87, 103, 119], anchor_idx=None)
        verify_picks(rec, .007, None, meta, 'test')
        with self.assertRaises(VerificationError):
            verify_picks(rec, .023, None, meta, 'test')
        with self.assertRaises(VerificationError):
            first_index(.0075, meta, 'test')

    def test_disruptive_anchor_from_true_parent(self):
        times = np.arange(4000) * .001
        meta = dict(times=times, rate=1000., down=3.999)
        leads = np.round(1000 * (meta['down'] - times), 6)
        weak = np.flatnonzero((leads > 30.) & (leads <= 125.))
        core = weak[np.linspace(0, len(weak) - 1, 6, dtype=int)].tolist()
        rec = dict(picks=core + [2000, 3000], anchor_idx=2000)
        verify_picks(rec, None, 2., meta, 'test')
        with self.assertRaises(VerificationError):
            verify_picks(rec, None, 3.969, meta, 'test')

    def test_startup_cannot_be_retracted(self):
        times = np.arange(200) * .001
        risk = np.full(len(times), .1)
        risk[0] = .91
        for delta in (LOW, HIGH):
            self.assertEqual(detect(risk, times, delta, .8429462313652039)[1], 0)

    def test_hot_reference_masks_passive_source_anchor(self):
        times = np.arange(200) * .001
        risk = np.where(times < .1, .4, .95)
        _, actual = detect(risk, times, INITIAL, .8429462313652039)
        self.assertIsNone(actual)
        source_line = np.exp(-np.logaddexp(0., -threshold(logit(.01), .05, INITIAL)))
        self.assertEqual(int(np.flatnonzero((times >= .1) & (risk >= source_line))[0]), 100)

    def test_every_truncated_prefix_preserves_first(self):
        times = np.arange(200) * .001
        risk = np.full(len(times), .01)
        risk[105:] = .9
        full_line, full_first = detect(risk, times, INITIAL, .8429462313652039)
        for end in (1, 99, 100, 101, 105, 106, 128, 199):
            line, first = detect(risk[:end], times[:end], INITIAL, .8429462313652039)
            np.testing.assert_array_equal(line, full_line[:end])
            self.assertEqual(first, full_first if full_first is not None and full_first < end else None)

    def test_receipt_rejects_math_grid_and_seal_mutations(self):
        from copy import deepcopy
        meta = dict(times=np.arange(200) * .001, rate=1000., down=None, prefix_n=100)
        q, spread = -5., .05
        rec = dict(index=None, prefix_n=100, delta=INITIAL, delta_next=INITIAL,
                   proposal=INITIAL, residual=0., q_raw=q, spread=spread,
                   line=threshold(q, spread, INITIAL), theta_sha='0'*64,
                   next_theta_sha='0'*64, seal='1'*64, run_ms=None,
                   prefix_logits=[q]*100)
        cfg = dict(sample_ms=1., source_threshold=.8429462313652039)
        self.assertEqual(verify_receipt(rec, None, meta, 'test', cfg), (1, 0))
        for key, value in (('line', rec['line'] + .1), ('q_raw', q + .1),
                           ('spread', .1), ('prefix_n', 101), ('seal', 'x'*64),
                           ('index', 1), ('run_ms', 1.), ('residual', .1)):
            altered = deepcopy(rec)
            altered[key] = value
            with self.assertRaises(VerificationError, msg=key):
                verify_receipt(altered, None, meta, 'test', cfg)

    def test_invalid_finite_and_hash(self):
        for value in (float('nan'), float('inf'), True, '0'):
            with self.assertRaises(VerificationError):
                finite(value, 'test')
        with self.assertRaises(VerificationError):
            hash_value('g' * 64, 'test')

    def test_independent_paired_flip_identity(self):
        rows = [dict(shot=1, down=1., first={'a': .99, 'b': .95}),
                dict(shot=2, down=None, first={'a': 0., 'b': None})]
        self.assertEqual(flips(rows, 'a', 'b'),
                         dict(gain_D=[1], lose_D=[], add_FP=[], drop_FP=[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', nargs='?', type=Path, default=ROOT / 'coupled_threshold.json')
    parser.add_argument('--self-test', action='store_true', help='only run independent math/witness unit tests')
    parser.add_argument('--raw-parent', action='store_true', help='only audit the original 360 raw outcomes and parent scores')
    parser.add_argument('--isolation', type=Path, help='compare a separately produced primary-only trajectory')
    args = parser.parse_args()
    if args.self_test:
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(MathTests))
        return 0 if result.wasSuccessful() else 1
    try:
        if args.raw_parent:
            _, ids, meta = load_parent()
            print(f'Original parent raw-HDF5 audit PASSED: {len(ids)} shots, '
                  f'{sum(m["down"] is not None for m in meta.values())} disruptive; '
                  'timely=135, TARDY=23, MISS=22, FP=31, TN=149, near=120.')
        else:
            verify(args.target, args.isolation)
    except (VerificationError, KeyError, TypeError, IndexError, OSError, json.JSONDecodeError) as error:
        print(f'Independent CPU verification FAILED: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
