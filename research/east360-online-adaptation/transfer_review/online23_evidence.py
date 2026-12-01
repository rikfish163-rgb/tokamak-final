"""Coverage gate for late/missed shots matched to actual false alarms. No training."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
WINDOW = 128
HALF = 32


def witness(row, cache, max_gap_ms):
    """One sealed endpoint per error shot, before cross-shot matching."""
    with np.load(cache / f"{row['shot']}.npz", allow_pickle=False) as archive:
        times, z, line, x, mask = (archive[k] for k in ('t', 'z', 'line', 'v', 'a'))
    n = len(times)
    assert (n, times[0], times[-1]) == (row['n'], row['start'], row['end'])
    assert x.shape == mask.shape == (n, 23) and z.shape == line.shape == (n,)
    hits = np.flatnonzero(z >= line)
    assert (float(times[hits[0]]) if len(hits) else None) == row['first']
    gaps = np.r_[0, np.cumsum(np.diff(times) * 1000 > max_gap_ms + 1e-7)]
    eligible = np.zeros(n, bool)
    eligible[WINDOW - 1:] = gaps[WINDOW - 1:] == gaps[:n - WINDOW + 1] if n >= WINDOW else False
    if row['kind'] == 'FP':
        i = int(hits[0])
        if not eligible[i]:
            return None, 'short_or_gapped_first_alarm'
    else:
        lead = np.round((row['down'] - times) * 1000., 6)
        ii = np.flatnonzero(eligible & (lead > 30.) & (lead <= 125.))
        if not len(ii):
            return None, 'no_full_window_before_deadline'
        i = int(ii[np.argmax(z[ii].astype(float) - line[ii])])
    early = slice(i - WINDOW + 1, i - WINDOW + 17)
    ip = np.abs(x[early, 9][mask[early, 9]]).astype(float)
    if not len(ip) or (ip_level := float(np.median(ip))) <= 0:
        return None, 'no_positive_current_level'
    good = mask[i - 2*HALF + 1:i + 1].all(axis=0)
    return dict(shot=row['shot'], rank=row['rank'], kind=row['kind'], index=i,
                time=float(times[i]), age_ms=float((times[i] - times[0]) * 1000.),
                current_level=ip_level, logit=float(z[i]), margin=float(z[i] - line[i]),
                mask=good.tolist()), None


def matched(positive, negative):
    """Maximum cardinality first, then minimum normalized context distance."""
    fields = lambda items, key: np.array([item[key] for item in items], float)
    diff = lambda key: fields(positive, key)[:, None] - fields(negative, key)
    log_ratio = lambda key: np.abs(np.log(fields(positive, key))[:, None]
                                  - np.log(fields(negative, key)))
    di, dt, dz = log_ratio('current_level') / np.log(1.25), log_ratio('age_ms') / np.log(2.), np.abs(diff('logit'))
    if positive and negative:
        a = np.array([item['mask'] for item in positive], bool)[:, None, :]
        b = np.array([item['mask'] for item in negative], bool)[None, :, :]
        shared = (a & b).sum(axis=2)
        mask_cost = (a != b).mean(axis=2)
    else:
        shared = np.zeros(dz.shape, int)
        mask_cost = np.zeros(dz.shape)
    current = di <= 1.
    context = current & (dt <= 1.)
    risk = context & (dz <= 1.)
    ok = risk & (shared > 0)
    cost = np.where(ok, di + dt + dz + mask_cost, 4 * (min(dz.shape) + 1))
    rows, cols = linear_sum_assignment(cost)
    pairs = [dict(positive=positive[i]['shot'], negative=negative[j]['shot'],
                  logit_gap=float(dz[i, j]), shared_columns=int(shared[i, j]))
             for i, j in zip(rows, cols, strict=True) if ok[i, j]]
    matched_shots = {p[k] for p in pairs for k in ('positive', 'negative')}
    return dict(counts=dict(all=int(ok.size), current=int(current.sum()), context=int(context.sum()),
                            risk=int(risk.sum()), shared_mask=int(ok.sum())), pairs=pairs,
                unmatched=[w['shot'] for w in positive + negative if w['shot'] not in matched_shots],
                best_context_logit_gap={str(w['shot']): float(dz[i, context[i]].min()) if context[i].any() else None
                                        for i, w in enumerate(positive)})


def run(cache):
    index = json.loads((cache / 'index.json').read_text())
    reference_path = ROOT / 'paired_forensics.json'
    reference = json.loads(reference_path.read_bytes())
    assert (index['order_hash'], index['contract'], index['rows']) == (
        reference['order_sha256'], reference['contract'], reference['rows'])
    cfg = index['contract']['config']
    assert cfg['min_lead_ms'] == 30 and cfg['hold_ms'] == 1 and len(index['rows']) == 360
    cases = [row for row in index['rows'] if row['kind'] in ('MISS', 'TARDY', 'FP')]
    assert dict(Counter(row['kind'] for row in cases)) == {'MISS': 22, 'TARDY': 23, 'FP': 31}
    by_block = [([], []) for _ in range(4)]
    excluded = []
    for row in cases:
        w, reason = witness(row, cache, cfg['max_gap_ms'])
        if w is None:
            excluded.append(dict(shot=row['shot'], block=row['block'] + 1, reason=reason))
        else:
            by_block[row['block']][int(row['kind'] == 'FP')].append(w)
    blocks = []
    prior_pairs = 0
    for b, (positive, negative) in enumerate(by_block, 1):
        entry = matched(positive, negative)
        blocks.append(dict(block=b, n_positive=len(positive), n_negative=len(negative),
                           previous_pairs=prior_pairs, **entry))
        prior_pairs += len(entry['pairs'])
    folds = [b['block'] for b in blocks if b['pairs'] and b['previous_pairs']]
    return dict(source_sha256=index['contract']['source_sha256'], order_sha256=index['order_hash'],
                reference_sha256=sha256(reference_path.read_bytes()).hexdigest(),
                index_sha256=sha256((cache / 'index.json').read_bytes()).hexdigest(),
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                blocks=blocks, excluded=excluded, forward_folds=folds,
                permits_readout=len(folds) >= 2,
                witnesses=[w for parts in by_block for part in parts for w in part])


if __name__ == '__main__':
    cache = Path(sys.argv[1]).resolve(strict=True)
    if not cache.is_relative_to('/tmp'):
        raise ValueError('use the private /tmp parent replay cache')
    result = run(cache)
    path = ROOT / 'online23_evidence.json'
    text = json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False) + '\n'
    if path.exists():
        assert path.read_text() == text, 'refuse to replace a different sealed result'
    else:
        tmp = path.with_suffix('.pending')
        tmp.write_text(text)
        tmp.replace(path)
    print(json.dumps({k: result[k] for k in ('blocks', 'excluded', 'forward_folds', 'permits_readout')},
                     ensure_ascii=False))
