"""Pre-stream density/position initialization and paired EAST360 replay."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
CODE = ROOT.parents[2]
ORDER = '3fefd51a0a1e16bb82735f59e8b332857eecd1c0d66102e6b4b413371a93ce97'
BUDGETS = (3, 5, 11)
MULTI_CHANNELS = ('ne_nG', 'dx_a')
ARM_SPECS = {'parent': (0, ())}
for _budget in BUDGETS:
    ARM_SPECS[f'density{_budget}'] = (_budget, ('ne_nG',))
    ARM_SPECS[f'multi{_budget}'] = (_budget, MULTI_CHANNELS)


def equal_shot_quantiles(prefixes):
    values = np.concatenate(prefixes)
    weights = np.concatenate([np.full(len(v), 1. / len(v)) for v in prefixes])
    order = np.argsort(values)
    positions = (weights[order].cumsum() - weights[order] / 2) / weights.sum()
    return np.interp([.25, .50, .75], positions, values[order])


def calibration():
    ids = sorted(json.loads((CODE/'zero_cold_start/artifacts/manifests.json').read_text())['east360'])
    assert len(set(ids)) == len(ids) == 360 and sha256(','.join(map(str, ids)).encode()).hexdigest() == ORDER
    files = {int(p.stem):p for p in (CODE.parent/'data/EAST/unified_hdf5').glob('*/*.hdf5')}
    donors = sorted(s for s in files if s < ids[0] and s not in ids)[-5:]
    assert donors == [54078,54094,54098,54099,54105]
    values, records = [], []
    for sid in donors:
        with h5py.File(files[sid], 'r') as f:
            ch = f['data/ne_nG']; start,rate = (float(ch.attrs[k]) for k in ('StartTime','SampleRate'))
            assert ch.ndim == 1 and len(ch)>=200 and abs(rate-1000)<1e-6 and np.isfinite(start)
            raw = np.array(ch[:200], dtype='<f8'); valid = raw[np.isfinite(raw)]
            assert len(valid)>=2 and np.ptp(valid)>0, 'invalid prefix: stop without replacement'
            values.append(valid); records.append(dict(shot=sid,start=start,rate=rate,n=len(valid),
                prefix_sha256=sha256(raw.tobytes()).hexdigest(),median=float(np.median(valid))))
    q = equal_shot_quantiles(values); assert q[2]-q[0]>0
    return ids,dict(channel='ne_nG',donors=records,center=q[1],scale=q[2]-q[0],quartiles=q.tolist(),
        n_eff=len(donors),labels_read=0,order_sha256=ORDER,method='200 sampling indices per donor; equal-shot midpoint weighted quantiles',
        leave_one_out=[equal_shot_quantiles(values[:i]+values[i+1:]).tolist() for i in range(5)])


def multifeature_calibration():
    """Read only two synchronous 200-sample prefixes, with the parent's masks."""
    ids, density5 = calibration()
    files = {int(p.stem): p for p in (CODE.parent/'data/EAST/unified_hdf5').glob('*/*.hdf5')}
    donors = sorted(s for s in files if s < ids[0] and s not in ids)
    assert donors == [53825, 54003, 54006, 54014, 54017, 54068,
                      54078, 54094, 54098, 54099, 54105]
    prefixes = {key: [] for key in MULTI_CHANNELS}
    records = []
    for sid in donors:
        record = {'shot': sid, 'channels': {}}
        clock = None
        with h5py.File(files[sid], 'r') as source:
            for key in MULTI_CHANNELS:
                channel = source[f'data/{key}']
                start, rate = (float(channel.attrs[k]) for k in ('StartTime', 'SampleRate'))
                assert channel.ndim == 1 and len(channel) >= 200
                assert np.isfinite(start) and np.isfinite(rate) and abs(rate - 1000.) <= .5
                current_clock = (start, rate, len(channel))
                if clock is not None:
                    assert abs(start - clock[0]) <= 1e-9
                    assert abs(rate - clock[1]) <= 1e-9 and len(channel) == clock[2]
                clock = current_clock
                raw = np.asarray(channel[:200], dtype='<f8')
                reader_values = raw.astype(np.float32)
                valid = np.isfinite(reader_values)
                if key == 'dx_a':
                    valid &= np.abs(reader_values) <= 1000.
                values = raw[valid]
                assert len(values) >= 2 and np.ptp(values) > 0, (sid, key)
                prefixes[key].append(values)
                record['channels'][key] = {
                    'n_valid': len(values), 'prefix_sha256': sha256(raw.tobytes()).hexdigest(),
                    'mask_sha256': sha256(valid.tobytes()).hexdigest(),
                    'median': float(np.median(values)),
                    'within_shot_iqr': float(np.subtract(*np.percentile(values, [75, 25]))),
                }
        record.update(start=clock[0], rate=clock[1], last_prefix_age_ms=199000./clock[1])
        records.append(record)
    budgets = {}
    for budget in BUDGETS:
        channels = {}
        for key in MULTI_CHANNELS:
            values = prefixes[key][-budget:]
            quartiles = equal_shot_quantiles(values)
            assert quartiles[2] > quartiles[0]
            leave_one_out = [equal_shot_quantiles(values[:i] + values[i+1:])
                             for i in range(budget)]
            assert all(q[2] > q[0] for q in leave_one_out)
            channels[key] = {
                'center': float(quartiles[1]), 'scale': float(quartiles[2] - quartiles[0]),
                'quartiles': quartiles.tolist(), 'n_eff': budget,
                'leave_one_out_quartiles': [q.tolist() for q in leave_one_out],
                'leave_one_out_center_z': [
                    float((np.median(values[i]) - q[1]) / (q[2] - q[0]))
                    for i, q in enumerate(leave_one_out)],
            }
            if budget == 5 and key == 'ne_nG':
                assert np.array_equal(quartiles, density5['quartiles'])
        budgets[str(budget)] = {'donors': donors[-budget:], 'channels': channels}
    return ids, {
        'coordinate_system': 'parent HDF5 file values; physical generation unverified',
        'method': '200 indices; equal-shot midpoint weighted quantiles; parent float32 masks',
        'order_sha256': ORDER, 'labels_read': 0, 'donors': records, 'budgets': budgets,
    }


def multifeature_states(names, prior, source_center, source_scale, cfg):
    from zero_cold_start import data, engine
    states = {}
    for name in names:
        state = engine.InterShotState.from_source(source_center, source_scale, cfg)
        budget, channels = ARM_SPECS[name]
        for key in channels:
            stats = prior['budgets'][str(budget)]['channels'][key]
            index = data.RAW23.index(key)
            state.target_center[index] = stats['center']
            state.target_scale[index] = stats['scale']
            state.target_n_eff[index] = stats['n_eff']
        states[name] = state
    return states


def multifeature_summary(rows, name, passive=False):
    decisions = [r['arms'][name]['passive_parent_multiplier'] if passive
                 else r['arms'][name] for r in rows]
    counts = {key: sum(d['kind'] == key for d in decisions)
              for key in ('TP_timely', 'TARDY', 'MISS', 'FP', 'TN')}
    n_disruptive = sum(r['disruptive'] for r in rows)
    n_normal = len(rows) - n_disruptive
    near = sum(d['kind'] == 'TP_timely' and d['lead_ms'] <= 3000. for d in decisions)
    covered = [(r, d) for r, d in zip(rows, decisions)
               if r['disruptive'] and r['advanced_ms'] is not None]
    return dict(
        counts, n_disruptive=n_disruptive, n_normal=n_normal, near=near,
        beyond_3s=counts['TP_timely'] - near,
        timely_tpr=counts['TP_timely'] / n_disruptive if n_disruptive else None,
        fpr=counts['FP'] / n_normal if n_normal else None,
        strict_fpr_budgets={str(p): {
            'max_fp': (n_normal * p - 1) // 100,
            'pass': 100 * counts['FP'] < p * n_normal,
        } for p in (20, 15, 10)},
        advanced_covered=len(covered),
        advanced_met=sum(d['lead_ms'] is not None and d['lead_ms'] > r['advanced_ms']
                         for r, d in covered),
    )


def paired_flips(rows, base, candidate):
    changed = {}
    for kind in ('TP_timely', 'FP'):
        changed[kind] = {
            'gained': [r['shot'] for r in rows if r['arms'][candidate]['kind'] == kind
                       and r['arms'][base]['kind'] != kind],
            'lost': [r['shot'] for r in rows if r['arms'][base]['kind'] == kind
                     and r['arms'][candidate]['kind'] != kind],
        }
    changed['kind_changes'] = [
        {'shot': r['shot'], 'before': r['arms'][base]['kind'],
         'after': r['arms'][candidate]['kind']}
        for r in rows if r['arms'][base]['kind'] != r['arms'][candidate]['kind']]
    return changed


def multifeature_replay(ids, prior, primary_only=False):
    """Use the existing engine; each arm owns its completed-shot feedback state."""
    import torch
    from zero_cold_start import backbone, data, engine, experiments
    from shot_memory import ARM, contract, digest, pack

    torch.manual_seed(133)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, checkpoint = backbone.load_source_model()
    cfg = experiments.locked_configs(float(checkpoint['val_threshold_fpr5']))[ARM]
    provenance = contract(cfg)
    assert provenance['source_sha256'] == '45b17a4d56b710c8ba349af53778c175a46112776ed1525dcd508953bb1d51e7'
    assert cfg.align_mode == 'shrinkage_robust' and cfg.hold_ms == 1
    source_center, source_scale = experiments.source_coords(checkpoint, cfg.align_mode)
    names = ['parent', 'multi5'] if primary_only else list(ARM_SPECS)
    states = multifeature_states(names, prior, source_center, source_scale, cfg)
    initial = {name: pack(state) for name, state in states.items()}
    references = json.loads((ROOT/'paired_forensics.json').read_text())['rows']
    density_reference = json.loads((ROOT/'external_prefix5_replay.json').read_text())['rows']
    advanced = data.read_advanced_time('EAST')
    curves_dir = Path(tempfile.mkdtemp(prefix='east360-multifeature-curves-'))
    runner_hash = digest(__file__)
    rows = []
    for rank, sid in enumerate(ids, 1):
        signals = data.read_signals('EAST', sid)
        times, values, available = (signals[k] for k in ('times', 'values', 'available'))
        before = {name: pack(state) for name, state in states.items()}
        predictions = {
            name: engine.run_shot_causal(
                sid, times, values, available,
                lambda x, a: backbone.predict_shot_proba(model, x, a),
                state, cfg, source_center, source_scale)
            for name, state in states.items()}
        assert before == {name: pack(state) for name, state in states.items()}
        elapsed = (times - times[0]) * 1000.
        arms, curves = {}, {'times': times}
        for name, prediction in predictions.items():
            post = prediction.threshold_curve[elapsed >= cfg.ref_ms]
            receipt = {
                'first': prediction.alarm_time,
                'seal': sha256(times.tobytes() + prediction.risk_curve.tobytes()
                               + prediction.threshold_curve.tobytes()).hexdigest(),
                'aligned_sha256': sha256(prediction.aligned_features.tobytes()).hexdigest(),
                'reference_risk': prediction.ref_risk, 'reference_spread': prediction.ref_spread,
                'post_threshold': float(post[0]) if len(post) else None, 'before': before[name],
                'first_age_ms': None if prediction.alarm_time is None else
                    round((prediction.alarm_time - times[0]) * 1000., 6),
                'saturation_counts': {
                    key: int(np.count_nonzero(available[:, data.RAW23.index(key)] & np.isclose(
                        np.abs((prediction.aligned_features[:, data.RAW23.index(key)].astype(float)
                                - source_center[data.RAW23.index(key)]) /
                               source_scale[data.RAW23.index(key)]), cfg.z_clip, atol=2e-4, rtol=0.)))
                    for key in MULTI_CHANNELS},
            }
            if name != 'parent':
                _, tau, index, _, _ = engine._detect(
                    prediction.risk_curve, times, cfg, before['parent']['multiplier'])
                receipt['passive_parent_multiplier'] = {
                    'first': None if index is None else float(times[index]),
                    'seal': sha256(times.tobytes() + prediction.risk_curve.tobytes()
                                   + tau.tobytes()).hexdigest(),
                }
            arms[name] = receipt
            curves[f'{name}_risk'] = prediction.risk_curve
            curves[f'{name}_threshold'] = prediction.threshold_curve
        # Persist predictions before opening the HDF5 outcome datasets.
        np.savez_compressed(curves_dir/f'{sid}.npz', **curves)
        disruptive, down = data.read_outcome('EAST', sid)
        row = {
            'rank': rank, 'shot': sid, 'n': len(times), 'start': float(times[0]),
            'rate': signals['rate'], 'disruptive': disruptive, 'down': down,
            'advanced_ms': advanced.get(sid) if disruptive else None,
            'signal_sha256': sha256(times.tobytes() + values.tobytes()
                                    + available.tobytes()).hexdigest(), 'arms': arms,
        }
        for name, prediction in predictions.items():
            receipt = arms[name]
            receipt['kind'], receipt['lead_ms'] = engine.classify_outcome(
                prediction, disruptive, down, cfg)
            if name != 'parent':
                passive = receipt['passive_parent_multiplier']
                passive['kind'] = classify_first(passive['first'], disruptive, down)
                passive['lead_ms'] = None if passive['first'] is None or down is None or \
                    passive['first'] > down + 1e-9 else \
                    round((down - passive['first']) * 1000., 6)
            reflection = engine.reflect_and_update(
                prediction, values, available, disruptive, down, states[name],
                cfg, source_center, source_scale)
            assert reflection.outcome == receipt['kind']
            receipt['reflection'] = asdict(reflection)
            receipt['after'] = pack(states[name])
        original = references[rank-1]
        assert (sid, arms['parent']['first'], down) == (
            original['shot'], original['first'], original['down'])
        assert arms['parent']['seal'] == density_reference[rank-1]['seal'][0]
        if 'density5' in arms:
            assert arms['density5']['first'] == density_reference[rank-1]['first'][1]
            assert arms['density5']['seal'] == density_reference[rank-1]['seal'][1]
        rows.append(row)
        if rank % 30 == 0:
            print(f'{rank}/360 predictions and feedback verified', flush=True)
    assert contract(cfg) == provenance and digest(__file__) == runner_hash
    assert pack(states['parent']) == json.loads((ROOT/'intershot360.json').read_text())[
        'checkpoint_states']['360']['old_joint']
    summaries = {name: multifeature_summary(rows, name) for name in names}
    result = {
        'schema': 'east360-multifeature-prefix-v1', 'primary': 'multi5',
        'provenance': provenance, 'runner_sha256': runner_hash,
        'protocol_sha256': digest(ROOT/'multifeature_prior_design.md'),
        'definitions_sha256': {key: digest(ROOT/key) for key in (
            'feature_definition_local.md', 'feature_definition_primary.md')},
        'source_center': source_center.tolist(), 'source_scale': source_scale.tolist(),
        'prior': prior, 'arms': names, 'initial_states': initial,
        'final_states': {name: pack(state) for name, state in states.items()},
        'curves_dir': str(curves_dir), 'rows': rows, 'all360': summaries,
        'first20': {name: multifeature_summary(rows[:20], name) for name in names},
        'blocks90': [{name: multifeature_summary(rows[i:i+90], name) for name in names}
                     for i in range(0, 360, 90)],
        'paired_vs_parent': {name: paired_flips(rows, 'parent', name)
                             for name in names if name != 'parent'},
        'paired_same_budget': {str(k): paired_flips(rows, f'density{k}', f'multi{k}')
                               for k in BUDGETS if f'density{k}' in names},
        'passive_parent_multiplier': {
            name: multifeature_summary(rows, name, passive=True)
            for name in names if name != 'parent'},
        'acceptance': {name: {
            'fpr_pass': summaries[name]['FP'] <= 35,
            'timely_pass': summaries[name]['TP_timely'] >= 136,
            'near_pass': summaries[name]['near'] >= 121,
        } for name in names if name != 'parent'},
    }
    if primary_only:
        full = json.loads((ROOT/'multifeature_prior_replay.json').read_text())
        assert full['prior'] == prior and full['provenance'] == provenance
        for actual, expected in zip(rows, full['rows'], strict=True):
            for name in names:
                assert actual['arms'][name] == expected['arms'][name], (actual['shot'], name)
            assert actual['signal_sha256'] == expected['signal_sha256']
        result['primary_repeat_matches'] = True
    return result


def classify_first(first, disruptive, down):
    """Independent strict-deadline arithmetic for receipts and passive alarms."""
    if not disruptive:
        return 'TN' if first is None else 'FP'
    if first is None or first > down + 1e-9:
        return 'MISS'
    return 'TP_timely' if round((down-first)*1000., 6) > 30. else 'TARDY'


def verify_multifeature(path):
    """Replay saved curves through the engine and independently score raw HDF5."""
    from zero_cold_start import data, engine
    result = json.loads(path.read_text())
    ids, prior = multifeature_calibration()
    assert result['schema'] == 'east360-multifeature-prefix-v1' and result['prior'] == prior
    assert result['arms'] in (list(ARM_SPECS), ['parent', 'multi5'])
    assert result['primary'] == 'multi5'
    assert result['runner_sha256'] == sha256(Path(__file__).read_bytes()).hexdigest()
    assert sha256((ROOT/'multifeature_prior_design.md').read_bytes()).hexdigest() == result['protocol_sha256']
    for name, expected in result['definitions_sha256'].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest() == expected
    for module, expected in result['provenance']['modules_sha256'].items():
        assert sha256((CODE/(module.replace('.', '/')+'.py')).read_bytes()).hexdigest() == expected
    assert sha256((data.ARTIFACTS/'jtext_source.pt').read_bytes()).hexdigest() == result['provenance']['source_sha256']
    cfg = engine.EngineConfig(**result['provenance']['config'])
    source_center, source_scale = (np.asarray(result[key], float)
                                   for key in ('source_center', 'source_scale'))
    states = multifeature_states(result['arms'], prior, source_center, source_scale, cfg)
    assert {name: state_record(state) for name, state in states.items()} == result['initial_states']
    curves_dir = Path(result['curves_dir'])
    advanced = data.read_advanced_time('EAST')
    parent_reference = json.loads((ROOT/'paired_forensics.json').read_text())
    density_reference = json.loads((ROOT/'external_prefix5_replay.json').read_text())['rows']
    assert result['provenance']['config'] == parent_reference['contract']['config']
    assert result['provenance']['source_sha256'] == parent_reference['contract']['source_sha256']
    for rank, (sid, row) in enumerate(zip(ids, result['rows'], strict=True), 1):
        assert (sid, rank) == (row['shot'], row['rank'])
        signals = data.read_signals('EAST', sid)
        times, values, available = (signals[k] for k in ('times', 'values', 'available'))
        assert (row['n'], row['start'], row['rate']) == (len(times), float(times[0]), signals['rate'])
        assert sha256(times.tobytes()+values.tobytes()+available.tobytes()).hexdigest() == row['signal_sha256']
        with np.load(curves_dir/f'{sid}.npz', allow_pickle=False) as curves:
            assert np.array_equal(times, curves['times'])
            predictions = {}
            for name, state in states.items():
                receipt = row['arms'][name]
                assert state_record(state) == receipt['before'], (sid, name, 'before')
                prediction = engine.run_shot_causal(
                    sid, times, values, available,
                    lambda x, a, name=name: curves[f'{name}_risk'],
                    state, cfg, source_center, source_scale)
                assert np.array_equal(prediction.threshold_curve, curves[f'{name}_threshold'])
                assert sha256(times.tobytes()+prediction.risk_curve.tobytes()+
                              prediction.threshold_curve.tobytes()).hexdigest() == receipt['seal']
                assert sha256(prediction.aligned_features.tobytes()).hexdigest() == receipt['aligned_sha256']
                hits = np.flatnonzero(prediction.risk_curve >= prediction.threshold_curve)
                first = None if not len(hits) else float(times[hits[0]])
                assert first == receipt['first'] == prediction.alarm_time
                assert prediction.ref_risk == receipt['reference_risk']
                assert prediction.ref_spread == receipt['reference_spread']
                elapsed = (times-times[0])*1000.
                post = prediction.threshold_curve[elapsed >= cfg.ref_ms]
                assert receipt['post_threshold'] == (float(post[0]) if len(post) else None)
                probabilities = np.clip(prediction.risk_curve[elapsed < cfg.ref_ms],
                                        cfg.eps, 1.-cfg.eps)
                logits = np.log(probabilities)-np.log1p(-probabilities)
                center = float(np.median(logits))
                spread = max(1.4826*float(np.median(np.abs(logits-center))), cfg.spread_floor)
                assert abs(spread-receipt['reference_spread']) < 1e-12
                assert abs(float(np.exp(-np.logaddexp(0., -center)))-receipt['reference_risk']) < 1e-12
                expected_age = None if first is None else round((first-times[0])*1000., 6)
                assert receipt['first_age_ms'] == expected_age
                for key in MULTI_CHANNELS:
                    column = data.RAW23.index(key)
                    normalized = (prediction.aligned_features[:, column].astype(float)
                                  - source_center[column]) / source_scale[column]
                    count = int(np.count_nonzero(available[:, column] & np.isclose(
                        np.abs(normalized), cfg.z_clip, atol=2e-4, rtol=0.)))
                    assert count == receipt['saturation_counts'][key]
                if name != 'parent':
                    _, tau, index, _, _ = engine._detect(
                        prediction.risk_curve, times, cfg, row['arms']['parent']['before']['multiplier'])
                    passive = receipt['passive_parent_multiplier']
                    assert passive['first'] == (None if index is None else float(times[index]))
                    assert sha256(times.tobytes()+prediction.risk_curve.tobytes()+
                                  tau.tobytes()).hexdigest() == passive['seal']
                predictions[name] = prediction
        disruptive, down = data.read_outcome('EAST', sid)
        assert (disruptive, down) == (row['disruptive'], row['down'])
        assert row['advanced_ms'] == (advanced.get(sid) if disruptive else None)
        for name, prediction in predictions.items():
            receipt = row['arms'][name]
            assert classify_first(receipt['first'], disruptive, down) == receipt['kind']
            expected_lead = None if not disruptive or receipt['first'] is None or \
                receipt['first'] > down+1e-9 else round((down-receipt['first'])*1000., 6)
            assert expected_lead == receipt['lead_ms']
            if name != 'parent':
                passive = receipt['passive_parent_multiplier']
                assert classify_first(passive['first'], disruptive, down) == passive['kind']
                passive_lead = None if not disruptive or passive['first'] is None or \
                    passive['first'] > down+1e-9 else round((down-passive['first'])*1000., 6)
                assert passive['lead_ms'] == passive_lead
            reflection = engine.reflect_and_update(
                prediction, values, available, disruptive, down, states[name],
                cfg, source_center, source_scale)
            assert asdict(reflection) == receipt['reflection']
            assert state_record(states[name]) == receipt['after'], (sid, name, 'after')
        archived = parent_reference['rows'][rank-1]
        assert (sid, row['arms']['parent']['first'], down) == (
            archived['shot'], archived['first'], archived['down'])
        assert row['arms']['parent']['seal'] == density_reference[rank-1]['seal'][0]
        if 'density5' in states:
            assert row['arms']['density5']['first'] == density_reference[rank-1]['first'][1]
            assert row['arms']['density5']['seal'] == density_reference[rank-1]['seal'][1]
    assert {name: state_record(state) for name, state in states.items()} == result['final_states']
    for name in states:
        assert multifeature_summary(result['rows'], name) == result['all360'][name]
        assert multifeature_summary(result['rows'][:20], name) == result['first20'][name]
        for block, start in zip(result['blocks90'], range(0, 360, 90), strict=True):
            assert multifeature_summary(result['rows'][start:start+90], name) == block[name]
        if name != 'parent':
            assert paired_flips(result['rows'], 'parent', name) == result['paired_vs_parent'][name]
            assert multifeature_summary(result['rows'], name, passive=True) == result[
                'passive_parent_multiplier'][name]
            summary = result['all360'][name]
            assert result['acceptance'][name] == {
                'fpr_pass': summary['FP'] <= 35, 'timely_pass': summary['TP_timely'] >= 136,
                'near_pass': summary['near'] >= 121,
            }
    for budget in BUDGETS:
        if f'density{budget}' in states:
            assert paired_flips(result['rows'], f'density{budget}', f'multi{budget}') == result[
                'paired_same_budget'][str(budget)]
    print(json.dumps({'verified_decisions': len(ids)*len(states),
                      'full_curves_and_feedback': True, 'all360': result['all360']},
                     ensure_ascii=False), flush=True)
    return result


def state_record(state):
    return {key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in asdict(state).items()}


def replay(ids,prior):
    import torch
    from zero_cold_start import backbone,data,engine,experiments
    from paired_forensics import ARM, SOURCE_HASH, classify, contract
    torch.manual_seed(133); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    model, ck = backbone.load_source_model(); cfg=experiments.locked_configs(float(ck['val_threshold_fpr5']))[ARM]
    assert contract(cfg)['source_sha256']==SOURCE_HASH and cfg.align_mode=='shrinkage_robust'
    sc,ss=experiments.source_coords(ck,cfg.align_mode); states=[engine.InterShotState.from_source(sc,ss,cfg) for _ in range(2)]
    j=data.RAW23.index(prior['channel']); a=states[1]; a.target_center[j],a.target_scale[j],a.target_n_eff[j]=prior['center'],prior['scale'],prior['n_eff']
    rows=[]
    for sid in ids:
        sig=data.read_signals('EAST',sid); t,v,m=(sig[k] for k in ('times','values','available'))
        preds=[engine.run_shot_causal(sid,t,v,m,lambda x,a: backbone.predict_shot_proba(model,x,a),s,cfg,sc,ss) for s in states]
        row=dict(shot=sid,first=[p.alarm_time for p in preds],seal=[sha256(t.tobytes()+p.risk_curve.tobytes()+p.threshold_curve.tobytes()).hexdigest() for p in preds])
        y,down=data.read_outcome('EAST',sid);row.update(down=down,kinds=[classify(f,down) for f in row['first']]); rows.append(row)
        for p,s in zip(preds,states): engine.reflect_and_update(p,v,m,y,down,s,cfg,sc,ss)
    ref=json.loads((ROOT/'paired_forensics.json').read_bytes())['rows']; assert [(r['shot'],r['first'][0],r['down']) for r in rows]==[(r['shot'],r['first'],r['down']) for r in ref]
    return dict(prior=prior,arms=['parent','prefix5'],rows=rows,all360=[dict(Counter(r['kinds'][i] for r in rows)) for i in range(2)])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--multifeature', action='store_true')
    parser.add_argument('--primary-only', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.primary_only and not (args.multifeature and args.replay and args.output):
        parser.error('--primary-only requires --multifeature --replay and --output')
    if args.verify:
        verify_multifeature(args.output or ROOT/'multifeature_prior_replay.json')
        raise SystemExit(0)
    ids, p = multifeature_calibration() if args.multifeature else calibration()
    if args.multifeature:
        if args.replay:
            out = multifeature_replay(ids, p, args.primary_only)
            path = ROOT/'multifeature_prior_replay.json'
            print(json.dumps(out['all360'], ensure_ascii=False), flush=True)
        else:
            out = p
            path = ROOT/'multifeature_prior.json'
            print(json.dumps(p, ensure_ascii=False), flush=True)
    elif args.replay:
        out=replay(ids,p); print(out['all360']); path=ROOT/'external_prefix5_replay.json'
    else:
        out=p; path=ROOT/'external_prefix5_prior.json'
        print(json.dumps(p,ensure_ascii=False),flush=True)
    path = args.output or path
    text=json.dumps(out,ensure_ascii=False,allow_nan=False,indent=1)+'\n'
    if path.exists(): assert path.read_text()==text, 'refuse to overwrite differing output'
    else:
        pending = path.with_suffix('.pending')
        pending.write_text(text)
        pending.replace(path)
