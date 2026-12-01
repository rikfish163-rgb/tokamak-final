"""Transactional Round-2 steps with an exact differentiable causal reference.

prefix_x/a/z0 contain EVERY startup endpoint (elapsed < ref_ms), in order.
Diagnostics cover full supplied prefixes and eight sampled witnesses, not full shots.
No data loading, controller fitting, or EAST experiment is performed here.
"""
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STEP_CAP = 0.05
LAM_PRIOR = 0.005
POS_WEIGHT, NEG_WEIGHT, PROT_WEIGHT = 2.0, 1.5, 0.5
GAMMA_POS, GAMMA_NEG, BETA_SHARP = 0.25, 0.25, 2.0
RMS_KEYS = ('margin', 'startup', 'q_raw', 'spread', 'line')
SCOPES = ('scalar', 'affine', 'H', 'H_B1', 'H_B2')


def _logit(p):
    return float(np.log(p) - np.log1p(-p))


def exact_median(x):
    """Average both central values when even; retain both autograd paths."""
    if x.ndim != 1 or not x.numel():
        raise ValueError('median requires a nonempty vector')
    ordered = x.sort(stable=True).values
    n = ordered.numel()
    return (ordered[(n - 1) // 2] + ordered[n // 2]) * 0.5


def reference(prefix, delta, cfg):
    """Double-precision detector statistics, differentiable to float32 logits.

    Raw-logit clipping equals logit(clip(expit(z), eps, 1-eps)); the MAD
    center is the unclamped median, not the subsequently capped anchor.
    """
    z = prefix.to(torch.float64).clamp(_logit(cfg.eps), _logit(1 - cfg.eps))
    q_raw = exact_median(z)
    mad = exact_median((z - q_raw).abs())
    spread = (1.4826 * mad).clamp_min(cfg.spread_floor)
    q_anchor = q_raw.clamp(_logit(cfg.r_floor), _logit(cfg.ref_cap))
    excess = torch.maximum(q_raw.new_tensor(float(delta)), cfg.k_spread * spread)
    uncapped = q_anchor + excess
    line = uncapped.clamp(_logit(cfg.tau_min), _logit(cfg.tau_max))
    return dict(q_raw=q_raw, mad=mad, spread=spread, q_anchor=q_anchor,
                uncapped=uncapped, line=line)


def _tensor_hash(items):
    h = sha256()
    for name, value in items:
        h.update(name.encode() + b'\0')
        x = value.detach().cpu().contiguous().numpy()
        h.update(str(x.dtype).encode() + str(x.shape).encode() + x.tobytes())
    return h.hexdigest()


class Learner:
    """One bounded Adam proposal; refusal preserves parameters AND moments.

    cfg is the unchanged detector config. Optional device/weight_batch_size are
    execution settings only; the Round-2 hyperparameters are not configurable.
    """
    def __init__(self, src, scope, cfg):
        if scope not in SCOPES:
            raise ValueError(scope)
        if cfg.threshold_mode != 'logit_margin' or cfg.hold_ms != 1:
            raise ValueError('coupled protocol requires logit_margin and one-point alarms')
        self.scope, self.cfg = scope, cfg
        self.device = torch.device(getattr(cfg, 'device', next(src.parameters()).device))
        self.batch_size = int(getattr(cfg, 'weight_batch_size', 256))
        if self.batch_size < 1:
            raise ValueError('positive weight_batch_size required')
        self.source_hash = _tensor_hash(src.state_dict().items())
        self.w0_sq = float(src.risk_head.weight.detach().square().sum())
        self.c0 = float(src.risk_head.bias.detach().reshape(-1)[0])
        self.net = None
        if scope in ('scalar', 'affine'):
            self.b = torch.zeros(1, device=self.device, requires_grad=True)
            self.params, self.names = [self.b], ['b']
            if scope == 'affine':
                self.a = torch.zeros(1, device=self.device, requires_grad=True)
                self.params, self.names = [self.a, self.b], ['a', 'b']
            self.initial = None
        else:
            self.net = deepcopy(src).to(device=self.device, dtype=torch.float32).eval()
            self.initial = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            self.params, self.names = [], []
            block = {'H_B1': 'encoder.layers.0.', 'H_B2': 'encoder.layers.1.'}.get(scope)
            for name, p in self.net.named_parameters():
                active = (name in ('risk_head.weight', 'risk_head.bias')
                          or (block is not None and name.startswith(block)))
                p.requires_grad_(active)
                if active:
                    self.params.append(p)
                    self.names.append(name)
            if not self.params:
                raise ValueError('missing risk head / temporal block')
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t_step = 0

    def prior(self):
        if self.scope == 'scalar':
            return LAM_PRIOR * self.b.square().sum()
        if self.scope == 'affine':
            s = self.a.exp()
            return LAM_PRIOR * ((s - 1).square() * self.w0_sq
                               + ((s - 1) * self.c0 + self.b).square()).sum()
        return LAM_PRIOR * sum((p - self.initial[n]).square().sum()
                               for n, p in zip(self.names, self.params))

    def _transform(self, z0):
        z0 = z0.to(torch.float32)
        return z0 + self.b if self.scope == 'scalar' else self.a.exp() * z0 + self.b

    @torch.no_grad()
    def predict(self, aligned, mask, z0):
        z0 = np.asarray(z0)
        if z0.ndim != 1 or len(aligned) != len(z0) or np.shape(mask) != np.shape(aligned):
            raise ValueError('matching raw logit vector and [T,23] arrays required')
        if self.net is None:
            return self._transform(torch.as_tensor(z0, device=self.device)).cpu().numpy()
        if not len(z0):
            return np.empty(0, dtype=np.float32)
        x = torch.as_tensor(np.asarray(aligned), dtype=torch.float32, device=self.device)
        a = torch.as_tensor(np.asarray(mask), dtype=torch.bool, device=self.device)
        w = self.net.cfg['window']
        x = F.pad(x, (0, 0, w - 1, 0)).unfold(0, w, 1).permute(0, 2, 1)
        a = F.pad(a, (0, 0, w - 1, 0)).unfold(0, w, 1).permute(0, 2, 1)
        return torch.cat([self.net(x[i:i+self.batch_size], a[i:i+self.batch_size])
                          for i in range(0, len(x), self.batch_size)]).cpu().numpy()

    def _tokens(self, x, a):
        net, c = self.net, self.net.cfg
        a = a & torch.isfinite(x)
        clean = torch.where(a, x, net.center)
        normalized = torch.asinh((clean - net.center) / net.scale)
        n, patches = len(x), c['window'] // c['patch']
        embedded = net.embedding(torch.cat((normalized, a.to(normalized.dtype)), -1)
                                 .reshape(n, patches, -1))
        valid = a.reshape(n, patches, -1).any(-1)
        embedded = torch.cat((embedded, net.cls.expand(n, -1, -1)), 1) + net.position
        valid = torch.cat((valid, torch.ones(n, 1, dtype=torch.bool, device=x.device)), 1)
        return embedded, ~valid

    @torch.no_grad()
    def _prepare(self, donors):
        if not donors or len({int(d['sid']) for d in donors}) != len(donors):
            raise ValueError('nonempty unique donor shots required')
        labels = [bool(d['y']) for d in donors]
        if not any(labels) or all(labels) or labels != sorted(labels, reverse=True):
            raise ValueError('positive donors then negative donors, both classes required')
        rows, all_z0, caches, masks = [], [], [], []
        h, offset = sha256(), 0
        for d in donors:
            p, picks = np.asarray(d['prefix_z0']), np.asarray(d['picks'])
            startup = np.asarray(d['startup'], dtype=bool)
            if (p.ndim != 1 or len(p) == 0 or picks.shape != (8,)
                    or len(set(picks.tolist())) != 8 or np.any(picks < 0)
                    or not np.issubdtype(picks.dtype, np.integer)
                    or startup.shape != (8,) or not np.array_equal(startup, picks < len(p))
                    or np.shape(d['z0']) != (8,)):
                raise ValueError('invalid full prefix / eight endpoint chronology')
            anchor = d['anchor_pos']
            if anchor is not None and (not d['y'] or not isinstance(anchor, (int, np.integer))
                                       or not 0 <= anchor < 8):
                raise ValueError('anchor_pos must identify a positive sampled endpoint')
            for xkey, akey, n in (('x', 'a', 8), ('prefix_x', 'prefix_a', len(p))):
                if np.shape(d[xkey]) != (n, 128, 23) or np.shape(d[akey]) != (n, 128, 23):
                    raise ValueError('donor windows must be [N,128,23]')
            z = np.concatenate((d['z0'], p)).astype(np.float32)
            if not np.isfinite(z).all():
                raise FloatingPointError('nonfinite source donor logits')
            all_z0.append(torch.as_tensor(z, device=self.device))
            h.update(f"{int(d['sid'])}:{int(d['y'])}:{anchor};".encode())
            h.update(picks.astype(np.int64).tobytes() + z.tobytes())
            rows.append(dict(sid=int(d['sid']), y=bool(d['y']), picks=picks,
                             startup=torch.as_tensor(startup, device=self.device),
                             anchor=anchor, end=slice(offset, offset+8),
                             prefix=slice(offset+8, offset+8+len(p)), prefix_n=len(p)))
            offset += len(z)
            if self.net is not None:
                x, a = np.concatenate((d['x'], d['prefix_x'])), np.concatenate((d['a'], d['prefix_a']))
                for i in range(0, len(z), self.batch_size):
                    tx = torch.as_tensor(x[i:i+self.batch_size], dtype=torch.float32, device=self.device)
                    ta = torch.as_tensor(a[i:i+self.batch_size], dtype=torch.bool, device=self.device)
                    tokens, pad = self._tokens(tx, ta)
                    if self.scope in ('H', 'H_B2'):
                        tokens = self.net.encoder.layers[0](tokens, src_key_padding_mask=pad)
                    if self.scope == 'H':
                        for layer in self.net.encoder.layers[1:]:
                            tokens = layer(tokens, src_key_padding_mask=pad)
                        if self.net.encoder.norm is not None:
                            tokens = self.net.encoder.norm(tokens)
                        tokens = self.net.norm(tokens[:, -1])
                    caches.append(tokens.detach())
                    masks.append(pad)
        return dict(rows=rows, z0=torch.cat(all_z0), cached=torch.cat(caches) if caches else None,
                    pad=torch.cat(masks) if masks else None, sha=h.hexdigest())

    def _raw(self, batch):
        if self.net is None:
            return self._transform(batch['z0'])
        outputs = []
        for i in range(0, len(batch['z0']), self.batch_size):
            tokens = batch['cached'][i:i+self.batch_size]
            if self.scope != 'H':
                pad = batch['pad'][i:i+self.batch_size]
                start = 0 if self.scope == 'H_B1' else 1
                for layer in self.net.encoder.layers[start:]:
                    tokens = layer(tokens, src_key_padding_mask=pad)
                if self.net.encoder.norm is not None:
                    tokens = self.net.encoder.norm(tokens)
                tokens = self.net.norm(tokens[:, -1])
            outputs.append(self.net.risk_head(tokens).squeeze(-1))
        return torch.cat(outputs)

    def _evaluate(self, batch, delta, raw=None):
        raw = self._raw(batch) if raw is None else raw
        margin, startup, q, spread, lines, per_shot, anchors = [], [], [], [], [], [], []
        for row in batch['rows']:
            z, prefix = raw[row['end']], raw[row['prefix']]
            ref = reference(prefix, delta, self.cfg)
            line = torch.where(row['startup'], ref['line'].new_tensor(_logit(self.cfg.source_threshold)),
                               ref['line'])
            m = z.to(torch.float64) - line
            margin.append(m)
            startup.append(prefix)
            q.append(ref['q_raw'])
            spread.append(ref['spread'])
            # One actual post-reference line per donor, as for q_raw and spread.
            lines.append(ref['line'])
            if row['anchor'] is not None:
                anchors.append(m[row['anchor']])
            per_shot.append(dict(row=row, raw=z, prefix=prefix, margin=m,
                                 endpoint_line=line, **ref))
        anchor = torch.stack(anchors) if anchors else None
        # Parent protection points are duplicated in the RMS just as in Round 2.
        margins = torch.cat(margin + ([anchor] if anchor is not None else []))
        vectors = dict(margin=margins, startup=torch.cat(startup), q_raw=torch.stack(q),
                       spread=torch.stack(spread), line=torch.stack(lines))
        u = torch.stack([s['margin'].amax() for s in per_shot if s['row']['y']])
        v = torch.stack([s['margin'].amax() for s in per_shot if not s['row']['y']])
        return dict(raw=raw, vectors=vectors, per_shot=per_shot, u=u, v=v, anchor=anchor)

    def _objective(self, batch, delta, raw=None):
        ev = self._evaluate(batch, delta, raw)
        lp = POS_WEIGHT * torch.sigmoid(GAMMA_POS - ev['u']).mean()
        ln = NEG_WEIGHT * F.softplus(ev['v'] + GAMMA_NEG, beta=BETA_SHARP).mean()
        la = (PROT_WEIGHT * F.softplus(GAMMA_POS - ev['anchor'], beta=BETA_SHARP).mean()
              if ev['anchor'] is not None else lp.new_zeros(()))
        prior = self.prior()
        return lp + ln + la + prior, ev, dict(l_pos=lp, l_neg=ln, l_prot=la, l_prior=prior)

    @staticmethod
    def _rms(after, before):
        return {k: float((after['vectors'][k] - before['vectors'][k]).double()
                         .square().mean().sqrt()) for k in RMS_KEYS}

    def _summary(self, ev):
        result = []
        for s in ev['per_shot']:
            r = s['row']
            m = s['margin'].detach().cpu().numpy()
            prefix = s['prefix'].detach().double().cpu().numpy()
            pm = prefix - _logit(self.cfg.source_threshold)
            hit = r['picks'][m >= 0]
            phit = np.flatnonzero(pm >= 0)
            sampled_first = int(hit.min()) if len(hit) else None
            prefix_first = int(phit[0]) if len(phit) else None
            observed = [i for i in (sampled_first, prefix_first) if i is not None]
            edges = np.flatnonzero(np.diff(np.r_[False, pm >= 0, False])).reshape(-1, 2)
            raw = s['raw'].detach().cpu().numpy()
            result.append(dict(
                sid=r['sid'], y=r['y'], picks=r['picks'].tolist(),
                coverage=dict(sampled_endpoints=8, full_startup_endpoints=r['prefix_n'],
                              full_shot=False, index_clock='recording endpoint index'),
                raw=raw.tolist(), margin=m.tolist(),
                endpoint_line=s['endpoint_line'].detach().cpu().tolist(),
                peak_margin=float(m.max()), mean_margin=float(m.mean()),
                anchor_margin=None if r['anchor'] is None else float(m[r['anchor']]),
                first_sampled_crossing=sampled_first, first_full_prefix_crossing=prefix_first,
                first_observed_crossing=min(observed) if observed else None,
                sampled_crossings=int(len(hit)), prefix_crossings=int(len(phit)),
                prefix_max_margin=float(pm.max()), prefix_mean_margin=float(pm.mean()),
                prefix_longest_run_points=int(max((j-i for i, j in edges), default=0)),
                prefix_raw_summary=dict(min=float(prefix.min()), max=float(prefix.max()),
                                        mean=float(prefix.mean()), rms=float(np.sqrt(np.mean(prefix**2)))),
                q_raw=float(s['q_raw']), q_anchor=float(s['q_anchor']), mad=float(s['mad']),
                spread=float(s['spread']), line=float(s['line']), uncapped_line=float(s['uncapped']),
                anchor_capped=bool(s['q_raw'] != s['q_anchor']),
                line_capped=bool(s['line'] != s['uncapped']),
            ))
        return result

    def update(self, donors, delta_old, delta_new):
        if not np.isfinite([delta_old, delta_new]).all():
            raise ValueError('finite fixed before/after controller deltas required')
        batch = self._prepare(donors)
        for p in self.params:
            p.grad = None
        obj, before, parts = self._objective(batch, delta_new)
        if not torch.isfinite(obj):
            raise FloatingPointError('nonfinite objective before weight step')
        obj.backward()
        grads = [p.grad.detach().clone() for p in self.params]
        if any(not torch.isfinite(g).all() for g in grads):
            raise FloatingPointError('nonfinite gradient')
        # Keep the baseline values but release the backward graph before proposals.
        with torch.no_grad():
            baseline_j, before, parts = self._objective(batch, delta_new)
            old_ev = self._evaluate(batch, delta_old, before['raw'])
            summaries = dict(before=self._summary(old_ev), threshold_only=self._summary(before))
            jf = float(baseline_j)
            loss_parts = {k: float(v.detach()) for k, v in parts.items()}
        del obj, parts
        old = [p.detach().clone() for p in self.params]
        norm = float(torch.sqrt(sum(g.square().sum() for g in grads)))
        accepted, halvings, after, j_after, alpha = False, 0, before, jf, 0.0
        rms = dict.fromkeys(RMS_KEYS, 0.0)
        last_trial, candidate_j = None, None
        attempts = []
        b1, b2, eps = 0.9, 0.999, 1e-8
        t_next = self.t_step + 1
        m_new = [b1*m + (1-b1)*g for m, g in zip(self.m, grads)]
        v_new = [b2*v + (1-b2)*g.square() for v, g in zip(self.v, grads)]
        mh = [m / (1-b1**t_next) for m in m_new]
        vh = [v / (1-b2**t_next) for v in v_new]
        directions = [-m / (v.sqrt()+eps) for m, v in zip(mh, vh)]
        slope = float(sum((g*d).sum() for g, d in zip(grads, directions)))
        completed = False
        fallback = slope >= 0
        if fallback:
            directions = [-g / (v.sqrt()+eps) for g, v in zip(grads, vh)]
        reason = 'zero_gradient' if norm < 1e-12 else 'no_output_response'
        try:
            with torch.no_grad():
                if norm >= 1e-12:
                    d_norm = float(torch.sqrt(sum(d.square().sum() for d in directions)))
                    max_d = max(float(d.abs().max()) for d in directions)
                    probe_eps = min(1e-3, 1e-3 / max(1.0, d_norm))
                    response = 0.0
                    for _ in range(5):
                        for p, o, d in zip(self.params, old, directions):
                            p.copy_(o + probe_eps*d)
                        probe = self._evaluate(batch, delta_new)
                        probe_rms = self._rms(probe, before)
                        # Joint sensitivity includes common-mode shifts invisible to margins.
                        measure = max(probe_rms.values())
                        if np.isfinite(measure) and measure > 1e-7:
                            response = measure / probe_eps
                            break
                        probe_eps *= 10
                    for p, o in zip(self.params, old):
                        p.copy_(o)
                    if response > 0:
                        alpha = min(STEP_CAP / response, 0.5 / max(max_d, 1e-12))
                        reason = 'backtracking_exhausted'
                        for h in range(13):
                            for p, o, d in zip(self.params, old, directions):
                                p.copy_(o + alpha*d)
                            cand_j, cand, _ = self._objective(batch, delta_new)
                            candidate_j = float(cand_j)
                            last_trial = self._rms(cand, before)
                            finite = (np.isfinite(candidate_j) and torch.isfinite(cand['raw']).all()
                                      and all(np.isfinite(v) for v in last_trial.values()))
                            bounded = all(v <= STEP_CAP + 1e-5 for v in last_trial.values())
                            attempts.append(dict(halvings=h, alpha=float(alpha),
                                                 J=candidate_j if np.isfinite(candidate_j) else None,
                                                 rms={k: v if np.isfinite(v) else None
                                                      for k, v in last_trial.items()}))
                            if finite and bounded and candidate_j <= jf - 1e-7:
                                accepted, halvings, after, j_after, rms = True, h, cand, candidate_j, last_trial
                                reason = 'accepted'
                                break
                            alpha *= 0.5
                        if not accepted:
                            halvings = 13
                summaries['after'] = self._summary(after)
            raw_delta = after['raw'].detach().double() - batch['z0'].double()
            result = dict(accepted=bool(accepted), J_before=jf, J_after=float(j_after),
                        delta_old=float(delta_old), delta_new=float(delta_new),
                        rms=rms, step_rms=rms['margin'], halvings=halvings, reason=reason,
                        alpha=float(alpha), gradient_norm=norm, direction_fallback=bool(fallback),
                        n_anchors=0 if before['anchor'] is None else int(len(before['anchor'])),
                        batch_sha256=batch['sha'], t_step=t_next if accepted else self.t_step,
                        past_mean_delta=float(raw_delta.mean()),
                        past_rms_delta=float(raw_delta.square().mean().sqrt()),
                        stages=summaries, attempts=attempts, **loss_parts)
            json.dumps(result, allow_nan=False)
            completed = True
        finally:
            # No optimizer writes occur until every diagnostic has succeeded.
            if not accepted or not completed:
                with torch.no_grad():
                    for p, o in zip(self.params, old):
                        p.copy_(o)
            for p in self.params:
                p.grad = None
        if accepted:
            self.m, self.v, self.t_step = m_new, v_new, t_next
        return result

    def fingerprint(self):
        net_hash = (self.source_hash if self.net is None
                    else _tensor_hash(self.net.state_dict().items()))
        param_hash = _tensor_hash(zip(self.names, self.params))
        opt_hash = _tensor_hash([(f'm:{i}', x) for i, x in enumerate(self.m)]
                                + [(f'v:{i}', x) for i, x in enumerate(self.v)])
        return sha256(f'{self.scope}|{net_hash}|{param_hash}|{opt_hash}|{self.t_step}'.encode()).hexdigest()

    def audit(self):
        out = dict(scope=self.scope, trainable=sum(p.numel() for p in self.params),
                   adam_steps=self.t_step, fingerprint=self.fingerprint(),
                   opt_hash=_tensor_hash([(f'm:{i}', x) for i, x in enumerate(self.m)]
                                         + [(f'v:{i}', x) for i, x in enumerate(self.v)]))
        if self.net is None:
            out['b'] = float(self.b.detach())
            if self.scope == 'affine':
                s = float(self.a.detach().exp())
                out.update(a=float(self.a.detach()), scale=s,
                           equiv_head_norm=float(np.sqrt((s-1)**2*self.w0_sq
                                                         + ((s-1)*self.c0+out['b'])**2)))
            else:
                out['norm'] = abs(out['b'])
            return out
        changed, allowed = {}, set(self.names)
        for name, p in self.net.named_parameters():
            d = p.detach() - self.initial[name]
            n = int(torch.count_nonzero(d))
            if name not in allowed and n:
                raise AssertionError('unauthorized parameter drift: ' + name)
            if name in allowed:
                changed[name] = [n, float(torch.linalg.vector_norm(d))]
        for name, b in self.net.named_buffers():
            if not torch.equal(b, self.initial[name]):
                raise AssertionError('buffer drift: ' + name)
        out.update(changed=changed, net_hash=_tensor_hash(self.net.state_dict().items()))
        return out


def _test_cfg():
    return SimpleNamespace(device='cpu', weight_batch_size=16, threshold_mode='logit_margin',
                           hold_ms=1, eps=1e-6, spread_floor=0.05, r_floor=1e-4,
                           ref_cap=0.45, k_spread=2.0, tau_min=1e-4, tau_max=0.995,
                           source_threshold=0.7258947)


class _SyntheticNet(nn.Module):
    """Small random instance of the actual source architecture, without asset reads."""
    def __init__(self):
        super().__init__()
        self.cfg = dict(window=128, patch=8, dim=8, heads=2, layers=2, ffn=16)
        self.register_buffer('center', torch.zeros(23))
        self.register_buffer('scale', torch.ones(23))
        self.embedding = nn.Linear(8 * 46, 8)
        self.position = nn.Parameter(torch.randn(1, 17, 8) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, 8))
        layer = nn.TransformerEncoderLayer(8, 2, 16, dropout=0., activation='gelu',
                                          batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(8)
        self.risk_head = nn.Linear(8, 1)
        with torch.no_grad():
            self.risk_head.bias.fill_(-3.)

    def forward(self, x, a):
        a = a & torch.isfinite(x)
        clean = torch.where(a, x, self.center)
        norm = torch.asinh((clean-self.center) / self.scale)
        tok = self.embedding(torch.cat((norm, a.to(norm.dtype)), -1).reshape(len(x), 16, -1))
        valid = a.reshape(len(x), 16, -1).any(-1)
        tok = torch.cat((tok, self.cls.expand(len(x), -1, -1)), 1) + self.position
        valid = torch.cat((valid, torch.ones(len(x), 1, dtype=torch.bool, device=x.device)), 1)
        tok = self.encoder(tok, src_key_padding_mask=~valid)
        return self.risk_head(self.norm(tok[:, -1])).squeeze(-1)


def _test_donors(src):
    rng = np.random.default_rng(741)
    donors = []
    for sid, y, p in ((1, True, 9), (2, False, 10)):
        n = 30
        values = rng.normal(size=(n, 23)).astype(np.float32)
        mask = rng.uniform(size=(n, 23)) > .1
        padded = np.pad(values, ((127, 0), (0, 0)))
        padded_a = np.pad(mask, ((127, 0), (0, 0)))
        x = np.stack([padded[i:i+128] for i in range(n)])
        a = np.stack([padded_a[i:i+128] for i in range(n)])
        with torch.no_grad():
            z = src(torch.from_numpy(x), torch.from_numpy(a)).numpy()
        picks = np.array([28, 17, 20, 13, 15, 23, 29, 25])
        donors.append(dict(sid=sid, y=y, picks=picks, x=x[picks], a=a[picks], z0=z[picks],
                           prefix_x=x[:p], prefix_a=a[:p], prefix_z0=z[:p],
                           startup=picks < p, anchor_pos=1 if y else None))
    return donors


def test_exact_reference_finite_differences():
    cfg = _test_cfg()
    for values, expected in (([-4., -3., -1.], -3.), ([-5., -4., -2., -1.], -3.)):
        x = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        m = exact_median(x)
        assert float(m) == expected
        m.backward()
        for i in range(len(x)):
            plus, minus = x.detach().clone(), x.detach().clone()
            plus[i] += 1e-6
            minus[i] -= 1e-6
            fd = (exact_median(plus)-exact_median(minus)) / 2e-6
            assert abs(float(fd-x.grad[i])) < 1e-8
    # Odd-prefix MAD has no ambiguous central absolute-deviation tie.
    for values, delta in (([-5.1, -4.8, -3.2, -2., -1.4], .3),
                          ([-3.015, -3., -2.99], 1.2),
                          ([2., 3., 4.5], 30.), ([-50., -40., -30.], -30.)):
        x = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        def objective(t):
            r = reference(t, delta, cfg)
            return r['line'] + .3*r['q_raw'] + .2*r['spread'] + .1*r['mad']
        objective(x).backward()
        for i in range(len(x)):
            plus, minus = x.detach().clone(), x.detach().clone()
            plus[i] += 1e-6
            minus[i] -= 1e-6
            fd = (objective(plus)-objective(minus)) / 2e-6
            assert abs(float(fd-x.grad[i])) < 1e-7
        clipped = np.clip(values, _logit(cfg.eps), _logit(1-cfg.eps))
        r = reference(x.detach(), delta, cfg)
        q = np.median(clipped)
        mad = np.median(np.abs(clipped-q))
        spread = max(1.4826*mad, cfg.spread_floor)
        line = np.clip(np.clip(q, _logit(cfg.r_floor), _logit(cfg.ref_cap))
                       + max(delta, cfg.k_spread*spread), _logit(cfg.tau_min), _logit(cfg.tau_max))
        assert np.allclose([float(r[k]) for k in ('q_raw', 'mad', 'spread', 'line')],
                           [q, mad, spread, line], rtol=0, atol=1e-12)
    # At a tied MAD the derivative is a deterministic subgradient, not a
    # smooth central FD. Check values, repeated paths, and one-sided bounds.
    grads = []
    for _ in range(2):
        x = torch.tensor([2., 3., 4.], dtype=torch.float64, requires_grad=True)
        mad0 = reference(x, 30., cfg)['mad']
        mad0.backward()
        grads.append(x.grad.clone())
        for i in range(3):
            plus, minus = x.detach().clone(), x.detach().clone()
            plus[i] += 1e-6
            minus[i] -= 1e-6
            left = float((mad0.detach()-reference(minus, 30., cfg)['mad'])/1e-6)
            right = float((reference(plus, 30., cfg)['mad']-mad0.detach())/1e-6)
            assert min(left, right)-1e-8 <= float(x.grad[i]) <= max(left, right)+1e-8
    assert torch.equal(*grads)
    even = reference(torch.tensor([-6., -4., -2., -1.], dtype=torch.float64), .3, cfg)
    assert float(even['q_raw']) == -3. and float(even['mad']) == 1.5
    # This explicitly catches incorrectly centering the MAD on the capped median.
    r = reference(torch.tensor([1., 3., 8.]), .2, cfg)
    assert float(r['q_raw']) == 3. and float(r['mad']) == 2.
    assert float(r['q_anchor']) == _logit(cfg.ref_cap)


def test_shift_invariance_and_prior():
    cfg = _test_cfg()
    prefix = torch.tensor([-4.5, -4., -3.5, -3., -2.5], dtype=torch.float64)
    end = torch.tensor([-1.5, -1.], dtype=torch.float64)
    for delta in (1., 3.):
        r0, r1 = reference(prefix, delta, cfg), reference(prefix+.2, delta, cfg)
        assert torch.allclose(r1['spread'], r0['spread'], atol=1e-12)
        assert torch.allclose(end-r0['line'], end+.2-r1['line'], atol=1e-12)
    src = _SyntheticNet().eval()
    affine, head = Learner(src, 'affine', cfg), Learner(src, 'H', cfg)
    with torch.no_grad():
        affine.a.fill_(.17)
        affine.b.fill_(-.23)
        scale = affine.a.exp()
        head.net.risk_head.weight.copy_(src.risk_head.weight*scale)
        head.net.risk_head.bias.copy_(src.risk_head.bias*scale+affine.b)
    assert abs(float(affine.prior()-head.prior())) < 1e-7


def test_cached_model_and_coupled_gradient():
    torch.manual_seed(133)
    src, cfg = _SyntheticNet().eval(), _test_cfg()
    source_hash = _tensor_hash(src.state_dict().items())
    donors = _test_donors(src)
    for scope in SCOPES:
        learner = Learner(src, scope, cfg)
        batch = learner._prepare(donors)
        raw = learner._raw(batch)
        assert torch.allclose(raw.detach(), batch['z0'], atol=2e-6, rtol=0), scope
        objective, _, parts = learner._objective(batch, 1.2)
        objective.backward()
        # Bias FD includes all prefix paths, not only the picked endpoint paths.
        p = learner.b if learner.net is None else learner.net.risk_head.bias
        grad = float(p.grad.reshape(-1)[0])
        with torch.no_grad():
            original = p.clone()
            p.reshape(-1)[0] += .01
            jp = float(learner._objective(batch, 1.2)[0])
            p.copy_(original)
            p.reshape(-1)[0] -= .01
            jm = float(learner._objective(batch, 1.2)[0])
            p.copy_(original)
        assert abs(grad - (jp-jm)/.02) < .003, (scope, grad, (jp-jm)/.02)
        result = learner.update(donors, 1.1, 1.2)
        json.dumps(result, allow_nan=False)
        assert set(result['rms']) == set(RMS_KEYS)
        assert all(v <= STEP_CAP+1e-5 for v in result['rms'].values())
        if result['accepted']:
            assert result['J_after'] <= result['J_before']-1e-7
        learner.audit()
        assert _tensor_hash(src.state_dict().items()) == source_hash
        # A late-listed earlier hit must win chronological sampled-first selection.
        custom = learner._evaluate(batch, 1.2, batch['z0'])
        s = custom['per_shot'][0]
        s['margin'] = torch.tensor([1., 1., -1., -1., -1., -1., -1., -1.])
        assert learner._summary(custom)[0]['first_sampled_crossing'] == 17
    no_anchor = [dict(d, anchor_pos=None) for d in donors]
    l = Learner(src, 'H', cfg)
    assert float(l._objective(l._prepare(no_anchor), 1.2)[2]['l_prot']) == 0


def test_transactional_refusal():
    torch.manual_seed(333)
    src, cfg = _SyntheticNet().eval(), _test_cfg()
    donors = _test_donors(src)
    l = Learner(src, 'affine', cfg)
    with torch.no_grad():
        l.b.fill_(.3)
    first = l.update(donors, 1.1, 1.2)
    assert first['accepted'], first['reason']
    before = l.fingerprint()
    original = l._objective
    def no_improvement(*args, **kwargs):
        j, ev, parts = original(*args, **kwargs)
        return j-j.detach()+1., ev, parts
    l._objective = no_improvement
    refused = l.update(donors, 1.2, 1.2)
    assert not refused['accepted'] and refused['halvings'] == 13
    assert refused['J_after'] == refused['J_before']
    assert all(v == 0 for v in refused['rms'].values())
    assert l.fingerprint() == before
    l._objective = original
    original_summary, calls = l._summary, []
    def fail_after_accept(ev):
        calls.append(None)
        if len(calls) == 3:
            raise RuntimeError('synthetic diagnostic failure')
        return original_summary(ev)
    l._summary = fail_after_accept
    try:
        l.update(donors, 1.2, 1.2)
    except RuntimeError as exc:
        assert str(exc) == 'synthetic diagnostic failure'
    else:
        raise AssertionError('failure injection did not fire')
    assert l.fingerprint() == before
    assert all(p.grad is None for p in l.params)
    l._summary = original_summary
    restored = l.update(donors, 1.2, 1.2)
    assert restored['accepted']
    # Even a moments-only mutation changes the full state fingerprint.
    hash0 = l.fingerprint()
    l.m[0].add_(1e-3)
    assert l.fingerprint() != hash0


def run_unit_checks():
    """CPU-only synthetic preflight; never loads source assets or EAST signals."""
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        for fn in (test_exact_reference_finite_differences, test_shift_invariance_and_prior,
                   test_cached_model_and_coupled_gradient, test_transactional_refusal):
            fn()
            print(fn.__name__ + ': PASS', flush=True)
    finally:
        torch.set_num_threads(old_threads)


if __name__ == '__main__':
    run_unit_checks()
