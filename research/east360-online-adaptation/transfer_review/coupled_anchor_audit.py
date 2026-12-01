"""Post-hoc binary crossings on the sealed primary trajectory. No training or new first times."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import inf
from statistics import median

import numpy as np

from coupled_verify import MAIN, PARENT, ROOT, SHADOW, grade, logit, raw_meta, threshold


def audit():
    blob = (ROOT / 'coupled_threshold.json').read_bytes()
    assert sha256(blob).hexdigest() == 'f9a1a1a861782fe2c793502246e39455a688e0219845b065e933557cc019b1ec'
    data = json.loads(blob)
    cfg = data['contract']['config']
    assert cfg['hold_ms'] == cfg['sample_ms'] == 1
    round2 = json.loads((ROOT / 'anchored_block_r2.json').read_bytes())['policies']
    totals, changes, drift = Counter(), defaultdict(list), defaultdict(list)
    peaks = defaultdict(list)
    for row in data['ledger']:
        sid = row['shot']
        meta = raw_meta(sid)
        down = meta['down']
        assert row['down'] == down
        group = 'D' if down is not None else 'N'
        src, own = (row['arms'][k] for k in (PARENT, MAIN))
        n = meta['prefix_n']
        assert n == own['prefix_n']
        times = meta['times'][:n]
        mask = np.ones(n, bool) if down is None else np.round((down-times)*1000, 6) > 30
        pre_z = max(np.asarray(own['prefix_logits'])[mask], default=-inf)
        pre = pre_z - logit(cfg['source_threshold'])
        assert abs(pre) > 1e-8
        peak_z = own['full_shot_stages'][0]['peak_z']  # as issued, before either update
        # max(pre_z, post_z) == peak_z; max(pre, post_z-L) == archived peak margin.
        tol = 1e-8
        lo, hi = (peak_z-tol if peak_z > pre_z+tol else -inf), peak_z+tol
        d = own['delta']
        for k, ref in ((MAIN, own), (SHADOW, src)):
            L = threshold(ref['q_raw'], ref['spread'], d)
            m = row['peak'][k]
            assert m >= pre-tol
            hi = min(hi, m+L+tol)
            if m > pre+tol:
                lo = max(lo, m+L-tol)
        assert lo <= hi, sid

        def hit(L):
            if pre >= 0 or lo >= L:
                return True
            if hi < L:
                return False
            raise ValueError(f'{sid}: post-prefix bounds straddle {L}; need original scores')

        issued = lambda k: grade(row['first'][k], down) in ('FP', 'TP_timely')
        bits = [hit(threshold(q['q_raw'], s['spread'], d)) for q in (src, own) for s in (src, own)]
        assert [bits[0], bits[3]] == [issued(SHADOW), issued(MAIN)]
        path = [issued(PARENT), hit(src['line']), bits[0], bits[3]]
        for label, value in zip(('src/src', 'src/own', 'own/src', 'own/own', 'union', 'intersection', 'own scores, parent line'), [*bits, any(bits), all(bits), path[1]]):
            totals[group, label] += value
        for i in range(3):
            if path[i] != path[i+1]:
                changes[group, i, 'gain' if path[i+1] else 'loss'].append(sid)
        if path[0] and not path[3]:
            changes[group, 'parent-only', ''.join(str(int(b)) for b in path)].append(sid)
        if group == 'D' and path == [True, False, False, False]:
            L = logit(cfg['source_threshold']) if src['startup'] else src['line']
            p = 1/(1+np.exp(-L)) + src['crossing_margin']
            print('lost under all three lines', sid, 'startup', src['startup'],
                  'parent first z, own best eligible z:', round(logit(p), 3), round(peak_z, 3))
            other = {}
            for pol, k in [('age_only', 'H_B1'), ('regime_old', 'H_B2')]:
                r2 = round2[pol]['ledger'][row['turn']-1]
                assert r2['shot'] == sid and r2['down'] == down
                other[pol+' '+k] = grade(r2['first'][k], down)
            print(sid, {k: grade(row['first'][k], down) for k in ('frozen_CQT','H_B1_fixed','H_B1_R')}, other)
        if len(set(bits)) > 1:
            changes[group, 'four lines', ''.join(str(int(b)) for b in bits)].append(sid)
            print('component changes', sid, 'center', own['q_anchor']-src['q_anchor'],
                  'width', max(d,2*own['spread'])-max(d,2*src['spread']),
                  'source / own probability lines', *(1/(1+np.exp(-threshold(ref['q_raw'],ref['spread'],d))) for ref in (src,own)),
                  'source / own first times', *(row['first'][k] for k in (SHADOW,MAIN)), 'down', down)
        drift[group, (row['turn']-1)//90].append(own['q_anchor']-src['q_anchor'])
        for k in (MAIN, SHADOW):
            peaks[k, group].append(row['peak'][k])
    for key, v in totals.items():
        print(*key, v)
    for key, shots in changes.items():
        print(*key, shots)
    print('four block median anchor shifts:', {str(k):round(median(v), 4) for k,v in drift.items()})
    for k in (MAIN, SHADOW):
        # Any single additive shift on the complete decision-margin trajectories, startup included.
        for cap in (17,26,35):   # strictly below 10, 15, 20 percent of 180 normals
            cutoff = np.nextafter(sorted(peaks[k,'N'], reverse=True)[cap], inf)
            print('posthoc strict budget', k, cap, cutoff, *(sum(x >= cutoff for x in peaks[k,g]) for g in 'DN'))


if __name__ == '__main__':
    audit()
