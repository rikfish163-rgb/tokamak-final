"""Decompose two sealed late crossings without sending counterfactuals into feedback."""
from copy import deepcopy
from hashlib import sha256
import itertools
import json

import numpy as np
import torch
from scipy.special import logit

from external_prefix5 import ROOT, calibration
from paired_forensics import ARM, backbone, data, engine, experiments, dump


def run():
    blob=(ROOT/'external_prefix5_replay.json').read_bytes()
    assert sha256(blob).hexdigest()=='1ea2713863b27b13e429bda2a65d4b44960ce3ad0887c3203f15e6aed7cc48a4'
    rows=json.loads(blob)['rows']; ids,prior=calibration(); torch.manual_seed(133)
    torch.use_deterministic_algorithms(True); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    model,ck=backbone.load_source_model(); cfg=experiments.locked_configs(float(ck['val_threshold_fpr5']))[ARM]
    sc,ss=experiments.source_coords(ck,cfg.align_mode); states=[engine.InterShotState.from_source(sc,ss,cfg) for _ in range(2)]
    j=data.RAW23.index('ne_nG'); states[1].target_center[j]=prior['center']; states[1].target_scale[j]=prior['scale']; states[1].target_n_eff[j]=5
    out={}; changes=[]; origins={}
    for sid,row in zip(ids,rows,strict=True):
        s=data.read_signals('EAST',sid);t,v,a=(s[k] for k in ('times','values','available'));ms=(t-t[0])*1000.
        def forward(state):
            return engine.run_shot_causal(sid,t,v,a,lambda x,m:backbone.predict_shot_proba(model,x,m),state,cfg,sc,ss)
        pred=list(map(forward,states)); assert row['shot']==sid
        assert [sha256(t.tobytes()+p.risk_curve.tobytes()+p.threshold_curve.tobytes()).hexdigest() for p in pred]==row['seal']
        y,down=data.read_outcome('EAST',sid);assert down==row['down']
        if sid in (59886,59935,60239):
            origins[sid]=dict(M=[st.multiplier for st in states],first=row['first'],
                startup=[p.alarm_idx is not None and ms[p.alarm_idx]<cfg.ref_ms for p in pred],
                lines=[p.threshold_curve[-1] for p in pred],
                peak_margin=[float((logit(p.risk_curve)-logit(p.threshold_curve)).max()) for p in pred],
                swapped_first=[[None if (idx:=engine._persistence(p.risk_curve,b.threshold_curve,t,cfg)) is None else float(t[idx]) for b in pred] for p in pred])
        if sid in (62592,64835):
            valid=np.round((down-t)*1000,6)>30; at=pred[0].alarm_idx
            def measure(risk,line):
                idx=engine._persistence(risk,line,t,cfg);margin=logit(risk)-logit(line)
                return dict(lead_ms=None if idx is None else round((down-t[idx])*1000,6),at_parent_p=risk[at],at_parent_line=line[at],margin=margin[at],best_timely=margin[valid].max())
            x={}; shared={}
            for score,q,spread,m in itertools.product(range(2),repeat=4):
                anchor=np.clip(pred[q].ref_risk,cfg.r_floor,cfg.ref_cap)
                line=engine._threshold(anchor,ms,pred[spread].ref_spread,cfg,states[m].multiplier)
                if q==spread==m: assert np.array_equal(line,pred[m].threshold_curve)
                x[f'{score}{q}{spread}{m}']=measure(pred[score].risk_curve,line)
            for name,k,l in [('replace_density',1,0),('transfer_density',0,1)]:
                st=deepcopy(states[k]);
                for f in ('target_center','target_scale','target_n_eff'): getattr(st,f)[j]=getattr(states[l],f)[j]
                p=forward(st);shared[name]=dict(with_own_line=measure(p.risk_curve,p.threshold_curve),with_parent_line=measure(p.risk_curve,pred[0].threshold_curve),max_risk_diff_from_density_donor=float(np.max(np.abs(p.risk_curve-pred[l].risk_curve))))
            out[sid]=dict(rank=len(changes)+1,points=len(t),parent_first_idx=at,ref=[p.ref_risk for p in pred],spread=[p.ref_spread for p in pred],M=[st.multiplier for st in states],density_state=[[getattr(st,f)[j] for f in ('target_center','target_scale','target_n_eff')] for st in states],mapped_differences=[data.RAW23[k] for k in np.flatnonzero(np.any(pred[0].aligned_features!=pred[1].aligned_features,axis=0))],density_at_parent=[v[at,j],*[p.aligned_features[at,j] for p in pred]],four_switches=x,state_swap=shared)
        before=[st.multiplier for st in states];recs=[engine.reflect_and_update(p,v,a,y,down,st,cfg,sc,ss) for p,st in zip(pred,states)]
        changes.append(dict(shot=sid,before=before,after=[st.multiplier for st in states],decisions=[r.outcome for r in recs],diagnosis=[r.root_cause for r in recs]))
        if sid==64835:break
    return dict(cases=out,history=changes,origins=origins,switch_order='score, clipped prefix median, spread, incoming M; 0=parent 1=calibrated')


if __name__=='__main__': dump(ROOT/'external_prefix5_cases.json',run())
