"""Independent CPU scoring and ledger verifier for anchored_block_r2.json.
Imports no training code, model, or archived labels."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
REFERENCE = '3fefd51a0a1e16bb82735f59e8b332857eecd1c0d66102e6b4b413371a93ce97'
RAW23 = ("Bt", "CIII", "MNM", "Mir_VV", "Mir_avg_amp", "Mir_avg_fre",
         "Z_proxy", "dx_a", "dy_a", "ip", "mode_number_n", "n=1 amplitude",
         "ne_nG", "qa_proxy", "sxr_kurt", "sxr_mean", "sxr_skew", "sxr_var",
         "v_loop", "xuv_kurt", "xuv_ratio", "xuv_skew", "xuv_var")
LOG_IP_TOL = float(np.log(1.25))


def grade(first, down):
    if down is None:
        return 'TN' if first is None else 'FP'
    if first is None or first > down + 1e-9:
        return 'MISS'
    return 'TP_timely' if round((down - first) * 1000.0, 6) > 30.0 else 'TARDY'


def read_raw_meta_and_t0(sid):
    path = ROOT.parents[3] / 'data/EAST/unified_hdf5' / str(sid // 100 * 100) / f'{sid}.hdf5'
    with h5py.File(path, 'r') as f:
        y = int(f['meta/IsDisrupt'][()])
        assert y in (0, 1)
        down = float(f['meta/DownTime'][()]) if y else None
        ip_ds = f['data/ip']
        t0 = float(ip_ds.attrs['StartTime'])
        rate = float(ip_ds.attrs['SampleRate'])
        n = len(ip_ds)
        v0 = np.array([float(np.float32(f[f'data/{ch}'][0])) for ch in RAW23], dtype=np.float32)
    a0 = np.isfinite(v0)
    a0[0] &= (abs(v0[0]) > 0.5) and (abs(v0[0]) < 5.0)
    a0[1] &= not np.isclose(v0[1], -10.0, atol=1e-2, rtol=0.0)
    a0[7] &= abs(v0[7]) <= 1000.0
    a0[8] &= abs(v0[8]) <= 1000.0
    a0[2] = False
    ip0 = abs(float(v0[9])) if (a0[9] and np.isfinite(v0[9]) and abs(float(v0[9])) > 0.0) else None
    return down, t0, rate, n, ip0, a0


def verify_policy(pol, pd, ids, meta):
    rows = pd['ledger']
    tr = pd['training']
    assert [r['shot'] for r in rows] == ids
    assert len(tr) == 360
    contribs = tuple(pd['pool_contributors'])
    assert contribs == ('parent', 'scalar', 'affine', 'H', 'H_B2', 'H_B1')
    firsts = {}
    total_issued = 0
    past_d, past_n = [], []

    for idx_pos, (r, u) in enumerate(zip(rows, tr, strict=True)):
        sid = r['shot']
        assert u['for_shot'] == sid
        down, t0, rate, n, ip0, a0 = meta[sid]
        assert r['down'] == down and len(r['pre_reveal_sha']) == 64

        # Independent causal first-sample gate check (used for passive H_B2_gated)
        if ip0 is None:
            nd = nn = 0
        else:
            nd = sum(1 for pi, pa in past_d if pi is not None and np.array_equal(a0, pa) and abs(np.log(ip0 / pi)) <= LOG_IP_TOL)
            nn = sum(1 for pi, pa in past_n if pi is not None and np.array_equal(a0, pa) and abs(np.log(ip0 / pi)) <= LOG_IP_TOL)
        expected_gate = (nd >= 1 and nn >= 1)
        assert r['gate'] == expected_gate and r['support'] == [nd, nn]
        assert u['gate'] == expected_gate and u['support'] == [nd, nn]
        if not expected_gate:
            assert r['first']['H_B2_gated'] == r['first']['parent']
        else:
            assert r['first']['H_B2_gated'] == r['first']['H_B2']

        for k, ftime in r['first'].items():
            if ftime is not None:
                ii = (ftime - t0) * rate
                assert -1e-5 <= ii <= n - 1 + 1e-5 and abs(ii - round(ii)) < 1e-6
            firsts[sid, k] = grade(ftime, down)
            total_issued += 1

        # Strict past-only donors, equal class batch sizes, step_rms cap & monotone J
        if idx_pos == 0 or not past_d or not past_n:
            assert u['donors'] is None and u['batch_sha256'] is None and u['stats'] == {}
        else:
            assert isinstance(u['batch_sha256'], str) and len(u['batch_sha256']) == 64
            d_list, n_list = u['donors']
            exp_kd = min(8, len(past_d))
            exp_kn = min(8, len(past_n))
            assert len(d_list) == len(set(d_list)) == exp_kd
            assert len(n_list) == len(set(n_list)) == exp_kn
            assert all(s in ids[:idx_pos] and meta[s][0] is not None for s in d_list)
            assert all(s in ids[:idx_pos] and meta[s][0] is None for s in n_list)
            for mname in ('scalar', 'affine', 'H', 'H_B2', 'H_B1'):
                st = u['stats'][mname]
                assert st['step_rms'] <= 0.05 + 1e-5, f'step_rms exceeded at {pol} {sid} {mname}'
                if st['accepted'] == 1:
                    assert st['J_after'] <= st['J_before'] - 1e-7
                if st['n_anchors'] == 0:
                    assert st['l_prot'] == 0.0 and st['sum_dJ_da'] == 0.0
                assert abs((st['sum_dJ_du'] + st['sum_dJ_dv'] + st['sum_dJ_da']) - st['sum_dJ_dz']) < 1e-9
                if mname == 'scalar':
                    assert st['dJ_db_total'] is not None and np.isfinite(st['dJ_db_total'])

        # Witness endpoint rules
        picks = np.array(u['after_reveal_indices'], dtype=int)
        assert len(picks) == 8 and len(set(picks.tolist())) == 8 and np.all((picks >= 0) & (picks < n))
        if down is not None:
            leads = np.round(1000.0 * (down - (t0 + picks / rate)), 6)
            assert np.all((leads > 30.0) & (leads <= 3000.0))
            assert np.sum(leads <= 125.0) >= 6
            pf = r['first']['parent']
            if pf is not None:
                p_lead = round(1000.0 * (down - pf), 6)
                if 30.0 < p_lead <= 3000.0:
                    assert u['anchor_idx'] == int(round((pf - t0) * rate))
                else:
                    assert u['anchor_idx'] is None
            else:
                assert u['anchor_idx'] is None
            past_d.append((ip0, a0))
        else:
            assert u['anchor_idx'] is None
            for c in contribs:
                cf = r['first'][c]
                if cf is not None:
                    cidx = int(round((cf - t0) * rate))
                    assert cidx in picks, f'missing mandatory FP anchor {c} at {pol} {sid}'
            past_n.append((ip0, a0))

    def chk(sub, stats_map):
        for k, a in stats_map.items():
            rr = [r for r in sub if k in r['first']]
            cc = Counter(firsts[r['shot'], k] for r in rr)
            assert all(cc[m] == v for m, v in a['counts'].items()) and sum(cc.values()) == len(rr)
            leads = [round(1000.0 * (r['down'] - r['first'][k]), 6) for r in rr if firsts[r['shot'], k] == 'TP_timely']
            assert [sum(x <= 125 for x in leads), sum(125 < x <= 3000 for x in leads), sum(x > 3000 for x in leads)] == a['timely_lead_bins']
            p = [r['peak'][k] for r in rr if r['down'] is not None]
            nv = sorted([r['peak'][k] for r in rr if r['down'] is None], reverse=True)
            for gate, v in a['posthoc'].items():
                top = (int(gate) * len(nv) - 1) // 100
                thr = nv[top]
                assert v == [sum(z > thr for z in p), sum(z > thr for z in nv)]

    chk(rows, pd['all360'])
    for b, d in enumerate(pd['blocks']):
        chk(rows[90 * b:90 * b + 90], d)
    chk(rows[270:], pd['suffix'])
    for edge, res in pd['paired'].items():
        a, b = edge.split('__')
        pairs = [(s, firsts[s, a], firsts[s, b]) for s in ids]
        for cat, lab in (('gain_D', 'TP_timely'), ('add_FP', 'FP'), ('lose_D', 'TP_timely'), ('drop_FP', 'FP')):
            assert [s for s, i, k in pairs if i != k and (k if cat in ('gain_D', 'add_FP') else i) == lab] == res[cat]

    assert pd['audit']['scalar']['trainable'] == 1
    assert pd['audit']['affine']['trainable'] == 2
    assert pd['audit']['H']['trainable'] == 65
    assert pd['audit']['H_B2']['trainable'] == 33537
    assert pd['audit']['H_B1']['trainable'] == 33537
    return total_issued, firsts


def main(target=None):
    jpath = Path(target) if target else ROOT / 'anchored_block_r2.json'
    j = json.loads(jpath.read_text())
    assert sha256((ROOT / 'anchored_block_r2.py').read_bytes()).hexdigest() == j['script']
    assert j['order'] == REFERENCE
    # Check Round 1 files untouched
    for fname, expected_sha in (('anchored_block.py', j['round1_provenance']['script_sha256']),
                                ('anchored_block.json', j['round1_provenance']['json_sha256']),
                                ('anchored_block_verify.py', j['round1_provenance']['verify_sha256'])):
        assert sha256((ROOT / fname).read_bytes()).hexdigest() == expected_sha, f'Round 1 file modified: {fname}'

    ids = [r['shot'] for r in j['policies']['age_only']['ledger']]
    assert len(ids) == len(set(ids)) == 360 and ids == sorted(ids)
    assert sha256(','.join(map(str, ids)).encode()).hexdigest() == REFERENCE
    meta = {sid: read_raw_meta_and_t0(sid) for sid in ids}
    assert sum(meta[s][0] is not None for s in ids) == 180

    total = 0
    pol_firsts = {}
    for pol in ('age_only', 'regime_old'):
        n_iss, f_map = verify_policy(pol, j['policies'][pol], ids, meta)
        total += n_iss
        pol_firsts[pol] = f_map
    # Verify cross-policy flips
    for arm, res in j['cross_policy_flips_old_to_age'].items():
        pairs = [(s, pol_firsts['regime_old'][s, arm], pol_firsts['age_only'][s, arm]) for s in ids]
        for cat, lab in (('gain_D', 'TP_timely'), ('add_FP', 'FP'), ('lose_D', 'TP_timely'), ('drop_FP', 'FP')):
            assert [s for s, i, k in pairs if i != k and (k if cat in ('gain_D', 'add_FP') else i) == lab] == res[cat]
    assert grade(0.97, 1.0) == 'TARDY' and grade(0.969999, 1.0) == 'TP_timely'
    print(f'Independent CPU scoring & ledger verification PASSED. Audited {total} arm-shot first alarms across 2 policies.')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
