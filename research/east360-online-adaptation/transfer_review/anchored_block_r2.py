"""Round 2 exploratory study: bounded 2*sigmoid positive bag + sharpened negative/anchor loss,
ungated symmetric ladders on age_only (primary exploratory) and regime_old (secondary diagnostic)
with strictly isolated per-policy causal witness pools."""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logit
import torch
from torch.nn import functional as F

from current_path import exact_z
from paired_forensics import (ARM, ORDER_HASH, SOURCE_HASH, backbone, contract,
                              data, digest, dump, engine, experiments, pack, windows)
from temporal_depth import flips, report, weighthash

OUT = Path(__file__).with_suffix('.json')
POLICIES = ('age_only', 'regime_old')
ROLES = dict(age_only='primary_exploratory', regime_old='secondary_diagnostic')
POOL_CONTRIBUTORS = ('parent', 'scalar', 'affine', 'H', 'H_B2', 'H_B1')
POOL_FP_ORDER = ('parent', 'H_B2', 'H', 'H_B1', 'affine', 'scalar')
LEARNERS = ('scalar', 'affine', 'H', 'H_B2', 'H_B1')

# Locked Round 2 hyperparameters (three-seat consensus)
STEP_CAP = 0.05
LAM_PRIOR = 0.005
POS_WEIGHT = 2.0
NEG_WEIGHT = 1.5
PROT_WEIGHT = 0.5
GAMMA_POS = 0.25
GAMMA_NEG = 0.25
BETA_SHARP = 2.0
LOG_IP_TOL = float(np.log(1.25))
LOG_AGE_TOL = float(np.log(2.0))
COV_TOL = 0.05


@dataclass
class Bag:
    sid: int
    y: bool
    picks: np.ndarray      # [8] int64
    x: np.ndarray          # [8, 128, 23] float32
    a: np.ndarray          # [8, 128, 23] bool
    line: np.ndarray       # [8] float64
    z0: np.ndarray         # [8] float64
    has_anchor: bool
    anchor_x: np.ndarray   # [128, 23] float32
    anchor_a: np.ndarray   # [128, 23] bool
    anchor_line: float
    anchor_z0: float
    anchor_idx: int
    ip0: float
    mask0: np.ndarray      # [23] bool
    key_age_ms: float
    key_cov: float


def proxy_match(ip_a, mask_a, ip_b, mask_b):
    if ip_a is None or ip_b is None or ip_a <= 0 or ip_b <= 0:
        return False
    return bool(np.array_equal(mask_a, mask_b) and abs(np.log(ip_a / ip_b)) <= LOG_IP_TOL)


def check_support_gate(ip0, mask0, bank):
    if ip0 is None or not np.isfinite(ip0) or ip0 <= 0:
        return False, 0, 0
    nd = sum(1 for b in bank[True] if proxy_match(ip0, mask0, b.ip0, b.mask0))
    nn = sum(1 for b in bank[False] if proxy_match(ip0, mask0, b.ip0, b.mask0))
    return (nd >= 1 and nn >= 1), nd, nn


def pick_disruptive(t, down, parent_margin, parent_alarm_idx):
    lead = np.round(1000.0 * (down - t), 6)
    weak = np.flatnonzero((lead > 30.0) & (lead <= 125.0))
    if len(weak) < 6:
        raise ValueError('insufficient core weak window grid')
    chosen = weak[np.linspace(0, len(weak) - 1, 6, dtype=int)].tolist()
    has_anchor = False
    anchor_idx = -1
    if parent_alarm_idx is not None:
        p_lead = round(1000.0 * (down - float(t[parent_alarm_idx])), 6)
        if 30.0 < p_lead <= 3000.0:
            has_anchor = True
            anchor_idx = int(parent_alarm_idx)
            if anchor_idx not in chosen:
                chosen.append(anchor_idx)
    all_in = np.flatnonzero((lead > 30.0) & (lead <= 3000.0))
    mid = np.flatnonzero((lead > 125.0) & (lead <= 3000.0))
    for pool in (mid, all_in):
        if len(chosen) >= 8 or len(pool) == 0:
            continue
        while len(chosen) < 8:
            allowed = np.ones(len(pool), bool)
            for c in chosen:
                allowed &= (np.abs(t[pool] - t[c]) * 1000.0 >= 16.0 - 1e-7)
            if not allowed.any():
                break
            best_local = int(np.argmax(np.where(allowed, parent_margin[pool], -np.inf)))
            chosen.append(int(pool[best_local]))
    while len(chosen) < 8:
        rem = [int(i) for i in all_in if int(i) not in chosen]
        if not rem:
            raise ValueError('cannot fill 8 unique endpoints in (30, 3000] ms')
        best = max(rem, key=lambda idx: float(parent_margin[idx]))
        chosen.append(best)
    picks = np.array(chosen, dtype=np.int64)
    assert len(picks) == 8 and len(set(chosen)) == 8
    assert np.all((lead[picks] > 30.0) & (lead[picks] <= 3000.0))
    key_idx = anchor_idx if has_anchor else int(chosen[3])
    key_age_ms = float(1000.0 * (t[key_idx] - t[0]))
    return picks, has_anchor, anchor_idx, key_age_ms


def pick_normal(t, margins_by_contrib, first_idx_by_contrib):
    chosen = []
    sources = []
    for name in POOL_FP_ORDER:
        idx = first_idx_by_contrib[name]
        if idx is not None and int(idx) not in chosen:
            chosen.append(int(idx))
            sources.append('fp:' + name)
    assert len(chosen) <= 8
    max_contrib = np.max(np.stack([margins_by_contrib[n] for n in POOL_FP_ORDER], axis=0), axis=0)
    allowed = np.ones(len(t), bool)
    for c in chosen:
        allowed &= (np.abs(t - t[c]) * 1000.0 >= 16.0 - 1e-7)
    curves = (('parent_peak', margins_by_contrib['parent']), ('pool_peak', max_contrib))
    step = 0
    while len(chosen) < 8:
        tag, curve = curves[step % 2]
        step += 1
        if allowed.any():
            idx = int(np.argmax(np.where(allowed, curve, -np.inf)))
        else:
            mask = np.ones(len(t), bool)
            mask[chosen] = False
            idx = int(np.argmax(np.where(mask, curve, -np.inf)))
        chosen.append(idx)
        sources.append(tag)
        allowed &= (np.abs(t - t[idx]) * 1000.0 >= 16.0 - 1e-7)
    picks = np.array(chosen, dtype=np.int64)
    assert len(picks) == 8 and len(set(chosen)) == 8
    for name in POOL_FP_ORDER:
        idx = first_idx_by_contrib[name]
        if idx is not None:
            assert int(idx) in chosen
    key_age_ms = float(1000.0 * (t[chosen[0]] - t[0]))
    return picks, sources, key_age_ms


def select_donors(bank_c, anchor_bag, policy, turn, include_anchor):
    K = min(8, len(bank_c))
    chosen = []
    if include_anchor:
        chosen.append(anchor_bag)
    rem = [b for b in bank_c if b.sid != anchor_bag.sid]
    n_local = min(4, K) - len(chosen)
    tiers = [0, 0, 0]
    if n_local > 0:
        if policy == 'age_only':
            local = rem[-n_local:][::-1]
            chosen.extend(local)
        elif policy == 'regime_old':
            t0, t1, t2 = [], [], []
            for b in rem:
                if proxy_match(b.ip0, b.mask0, anchor_bag.ip0, anchor_bag.mask0):
                    age_ok = abs(np.log((b.key_age_ms + 50.0) / (anchor_bag.key_age_ms + 50.0))) <= LOG_AGE_TOL
                    cov_ok = abs(b.key_cov - anchor_bag.key_cov) <= COV_TOL
                    if age_ok and cov_ok:
                        t0.append(b)
                    else:
                        t1.append(b)
                else:
                    t2.append(b)
            for ti, grp in enumerate((t0, t1, t2)):
                take = grp[:max(0, n_local - (len(chosen) - int(include_anchor)))]
                chosen.extend(take)
                tiers[ti] = len(take)
        else:
            raise ValueError(policy)
    n_global = K - len(chosen)
    if n_global > 0:
        used_ids = {b.sid for b in chosen}
        rest = [b for b in bank_c if b.sid not in used_ids]
        if len(rest) <= n_global:
            chosen.extend(rest)
        else:
            splits = np.array_split(np.arange(len(rest)), n_global)
            chosen.extend(rest[int(g[(turn + j) % len(g)])] for j, g in enumerate(splits))
    assert len(chosen) == K and len({b.sid for b in chosen}) == K
    return chosen, tiers


def hash_batch(pol, ps, ns):
    h = sha256(pol.encode())
    for grp in (ps, ns):
        h.update(b'|')
        for b in grp:
            h.update(f'{b.sid}:{int(b.y)}:{int(b.has_anchor)}:{b.anchor_idx};'.encode())
            h.update(b.picks.tobytes())
            h.update(b.line.tobytes())
            h.update(b.z0.tobytes())
    return h.hexdigest()


def build_batch(pol, ps, ns, device='cuda'):
    ten = lambda arr, dt=torch.float32: torch.as_tensor(np.stack(arr), dtype=dt, device=device)
    xp = ten([b.x for b in ps]).flatten(0, 1)
    ap = ten([b.a for b in ps], torch.bool).flatten(0, 1)
    lp = ten([b.line for b in ps], torch.float32)
    zp0 = ten([b.z0 for b in ps], torch.float32)
    xn = ten([b.x for b in ns]).flatten(0, 1)
    an = ten([b.a for b in ns], torch.bool).flatten(0, 1)
    ln = ten([b.line for b in ns], torch.float32)
    zn0 = ten([b.z0 for b in ns], torch.float32)
    ancs = [b for b in ps if b.has_anchor]
    if ancs:
        xa = ten([b.anchor_x for b in ancs])
        aa = ten([b.anchor_a for b in ancs], torch.bool)
        la = torch.as_tensor([b.anchor_line for b in ancs], dtype=torch.float32, device=device)
        za0 = torch.as_tensor([b.anchor_z0 for b in ancs], dtype=torch.float32, device=device)
    else:
        xa = aa = la = za0 = None
    return dict(
        sha=hash_batch(pol, ps, ns),
        xp=xp, ap=ap, lp=lp, zp0=zp0, xn=xn, an=an, ln=ln, zn0=zn0,
        xa=xa, aa=aa, la=la, za0=za0, kd=len(ps), kn=len(ns), ka=len(ancs),
    )


class BaseStepLearner:
    """Locked Round 2 objective + deterministic output-space bounded Adam step."""
    def __init__(self, params):
        self.params = list(params)
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t_step = 0

    def _eval_batch(self, batch):
        raise NotImplementedError

    def prior(self):
        raise NotImplementedError

    def _objective(self, batch):
        zp, zn, za = self._eval_batch(batch)
        u = (zp - batch['lp']).amax(dim=1)
        v = (zn - batch['ln']).amax(dim=1)
        l_pos = POS_WEIGHT * torch.sigmoid(GAMMA_POS - u).mean()
        l_neg = NEG_WEIGHT * F.softplus(v + GAMMA_NEG, beta=BETA_SHARP).mean()
        if za is not None:
            a = za - batch['la']
            l_prot = PROT_WEIGHT * F.softplus(GAMMA_POS - a, beta=BETA_SHARP).mean()
        else:
            a = None
            l_prot = zp.new_tensor(0.0)
        l_prior = self.prior()
        total = l_pos + l_neg + l_prot + l_prior
        parts = [zp.reshape(-1), zn.reshape(-1)] + ([za.reshape(-1)] if za is not None else [])
        diag = dict(u=u, v=v, a=a, l_pos=l_pos, l_neg=l_neg, l_prot=l_prot, l_prior=l_prior)
        return total, torch.cat(parts), diag

    def step(self, batch):
        for p in self.params:
            p.grad = None
        obj, z_before_g, diag = self._objective(batch)
        if not torch.isfinite(obj):
            raise FloatingPointError('nonfinite objective before step')
        obj.backward()
        grads = [p.grad.detach() for p in self.params]
        if any(not torch.isfinite(g).all() for g in grads):
            raise FloatingPointError('nonfinite gradient')

        with torch.no_grad():
            u_d = diag['u'].detach()
            v_d = diag['v'].detach()
            a_d = diag['a'].detach() if diag['a'] is not None else None
            sig_u = torch.sigmoid(GAMMA_POS - u_d)
            sum_dJ_du = float((-(POS_WEIGHT / len(u_d)) * sig_u * (1.0 - sig_u)).sum())
            sum_dJ_dv = float(((NEG_WEIGHT / len(v_d)) * torch.sigmoid(BETA_SHARP * (v_d + GAMMA_NEG))).sum())
            if a_d is not None and len(a_d) > 0:
                sum_dJ_da = float((-(PROT_WEIGHT / len(a_d)) * torch.sigmoid(BETA_SHARP * (GAMMA_POS - a_d))).sum())
                a_med = float(a_d.median())
                n_anc = int(len(a_d))
            else:
                sum_dJ_da = 0.0
                a_med = None
                n_anc = 0
            u_med = float(u_d.median())
            v_med = float(v_d.median())
            sum_dJ_dz = sum_dJ_du + sum_dJ_dv + sum_dJ_da
            l_pos_f = float(diag['l_pos'].detach())
            l_neg_f = float(diag['l_neg'].detach())
            l_prot_f = float(diag['l_prot'].detach())
            l_prior_f = float(diag['l_prior'].detach())

        dJ_db_total = None
        if isinstance(self, ScalarLearner):
            dJ_db_total = float(self.b.grad.detach().item())
            dJ_db_ref = sum_dJ_dz + 2.0 * LAM_PRIOR * float(self.b.detach().item())
            assert abs(dJ_db_total - dJ_db_ref) < 1e-4, f'scalar dJ/db mismatch: {dJ_db_total} vs {dJ_db_ref}'

        g_norm = float(torch.sqrt(sum(g.square().sum() for g in grads)))
        z0_parts = [batch['zp0'].reshape(-1), batch['zn0'].reshape(-1)]
        if batch['za0'] is not None:
            z0_parts.append(batch['za0'].reshape(-1))
        all_z0 = torch.cat(z0_parts)
        z_before = z_before_g.detach()
        j_before = float(obj.detach())

        def pack_out(j_after, step_rms, halvings, accepted, z_after):
            delta = z_after - all_z0
            return dict(
                J_before=j_before, J_after=j_after,
                l_pos=l_pos_f, l_neg=l_neg_f, l_prot=l_prot_f, l_prior=l_prior_f,
                n_anchors=n_anc, u_med=u_med, v_med=v_med, a_med=a_med,
                sum_dJ_du=sum_dJ_du, sum_dJ_dv=sum_dJ_dv, sum_dJ_da=sum_dJ_da,
                sum_dJ_dz=sum_dJ_dz, dJ_db_total=dJ_db_total,
                step_rms=step_rms, halvings=halvings, accepted=accepted,
                past_mean_delta=float(delta.mean()),
                past_rms_delta=float(delta.square().mean().sqrt()),
            )

        if g_norm < 1e-12:
            return pack_out(j_before, 0.0, 0, 0, z_before)

        t_next = self.t_step + 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        m_new = [b1 * m + (1.0 - b1) * g for m, g in zip(self.m, grads)]
        v_new = [b2 * v + (1.0 - b2) * g.square() for v, g in zip(self.v, grads)]
        m_hat = [m / (1.0 - b1 ** t_next) for m in m_new]
        v_hat = [v / (1.0 - b2 ** t_next) for v in v_new]
        dirs = [-mh / (vh.sqrt() + eps) for mh, vh in zip(m_hat, v_hat)]
        slope = float(sum((g * d).sum() for g, d in zip(grads, dirs)))
        if slope >= 0.0:
            dirs = [-g / (vh.sqrt() + eps) for g, vh in zip(grads, v_hat)]
        d_norm = float(torch.sqrt(sum(d.square().sum() for d in dirs)))
        max_d = max(float(d.abs().max()) for d in dirs)

        with torch.no_grad():
            old = [p.clone() for p in self.params]
            eps_probe = min(1e-3, 1e-3 / max(1.0, d_norm))
            s_per_unit = 0.0
            for _ in range(5):
                for p, o, d in zip(self.params, old, dirs):
                    p.copy_(o + eps_probe * d)
                _, z_probe, _ = self._objective(batch)
                probe_rms = float((z_probe - z_before).square().mean().sqrt())
                if probe_rms > 1e-7:
                    s_per_unit = probe_rms / eps_probe
                    break
                eps_probe *= 10.0
            for p, o in zip(self.params, old):
                p.copy_(o)
            if s_per_unit <= 0.0:
                return pack_out(j_before, 0.0, 0, 0, z_before)
            alpha = min(STEP_CAP / s_per_unit, 0.5 / max(max_d, 1e-12))
            accepted = 0
            halvings = 0
            j_after = j_before
            step_rms = 0.0
            z_after = z_before
            for h in range(13):
                for p, o, d in zip(self.params, old, dirs):
                    p.copy_(o + alpha * d)
                cand_j, cand_z, _ = self._objective(batch)
                cand_jf = float(cand_j)
                cand_rms = float((cand_z - z_before).square().mean().sqrt())
                if (np.isfinite(cand_jf) and torch.isfinite(cand_z).all()
                        and cand_rms <= STEP_CAP + 1e-5 and cand_jf <= j_before - 1e-7):
                    accepted = 1
                    halvings = h
                    j_after = cand_jf
                    step_rms = cand_rms
                    z_after = cand_z
                    break
                alpha *= 0.5
            if accepted:
                self.m, self.v, self.t_step = m_new, v_new, t_next
            else:
                for p, o in zip(self.params, old):
                    p.copy_(o)
                halvings = 13
            return pack_out(j_after, step_rms, halvings, accepted, z_after)


class ScalarLearner(BaseStepLearner):
    def __init__(self, device='cuda'):
        self.b = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
        super().__init__([self.b])

    def _eval_batch(self, batch):
        zp = batch['zp0'] + self.b
        zn = batch['zn0'] + self.b
        za = (batch['za0'] + self.b) if batch['za0'] is not None else None
        return zp, zn, za

    def prior(self):
        return LAM_PRIOR * self.b.square().sum()

    def predict_z(self, z0):
        return z0.astype(np.float64) + float(self.b.detach().cpu().item())

    def audit(self):
        bv = float(self.b.detach().cpu().item())
        return dict(trainable=1, b=bv, norm=abs(bv))


class AffineLearner(BaseStepLearner):
    """z = exp(a)*z0 + b with exact equivalent source-head L2 prior."""
    def __init__(self, src, device='cuda'):
        self.a = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
        self.b = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
        self.w0_sq = float(src.risk_head.weight.detach().square().sum().item())
        self.c0 = float(src.risk_head.bias.detach().reshape(-1)[0].item())
        super().__init__([self.a, self.b])

    def _eval_batch(self, batch):
        s = torch.exp(self.a)
        zp = s * batch['zp0'] + self.b
        zn = s * batch['zn0'] + self.b
        za = (s * batch['za0'] + self.b) if batch['za0'] is not None else None
        return zp, zn, za

    def prior(self):
        s = torch.exp(self.a)
        return LAM_PRIOR * (((s - 1.0).square() * self.w0_sq) + ((s - 1.0) * self.c0 + self.b).square()).sum()

    def predict_z(self, z0):
        av = float(self.a.detach().cpu().item())
        bv = float(self.b.detach().cpu().item())
        return float(np.exp(av)) * z0.astype(np.float64) + bv

    def audit(self):
        av = float(self.a.detach().cpu().item())
        bv = float(self.b.detach().cpu().item())
        s = float(np.exp(av))
        eq_norm = float(np.sqrt(((s - 1.0) ** 2) * self.w0_sq + ((s - 1.0) * self.c0 + bv) ** 2))
        return dict(trainable=2, a=av, scale=s, b=bv, equiv_head_norm=eq_norm)


class BlockLearner(BaseStepLearner):
    def __init__(self, src, scope):
        self.net = deepcopy(src).eval()
        self.scope = scope
        ref = dict(src.named_parameters())
        self.active = []
        for name, p in self.net.named_parameters():
            on = (name in ('risk_head.weight', 'risk_head.bias')
                  or (scope == 'H_B2' and name.startswith('encoder.layers.1.'))
                  or (scope == 'H_B1' and name.startswith('encoder.layers.0.')))
            p.requires_grad_(on)
            if on:
                self.active.append((name, p, ref[name].detach()))
        super().__init__([p for _, p, _ in self.active])

    def _eval_batch(self, batch):
        zp = self.net(batch['xp'], batch['ap']).reshape(batch['kd'], 8)
        zn = self.net(batch['xn'], batch['an']).reshape(batch['kn'], 8)
        za = self.net(batch['xa'], batch['aa']).reshape(batch['ka']) if batch['ka'] > 0 else None
        return zp, zn, za

    def prior(self):
        return LAM_PRIOR * sum((p - ref).square().sum() for _, p, ref in self.active)

    def predict_z(self, aligned_x, avail):
        return exact_z(self.net, aligned_x, avail)[1].astype(np.float64)

    def audit(self, src):
        ref = dict(src.named_parameters())
        allowed = {k for k, _, _ in self.active}
        changed = {}
        total = 0
        for name, p in self.net.named_parameters():
            d = p.detach() - ref[name].detach()
            n = int(torch.count_nonzero(d))
            assert not (n and name not in allowed), f'unauthorized param change: {name}'
            if name in allowed:
                total += p.numel()
                changed[name] = [n, float(torch.linalg.vector_norm(d))]
        for (k, v), (l, u) in zip(src.named_buffers(), self.net.named_buffers(), strict=True):
            assert k == l and torch.equal(v, u)
        return dict(trainable=total, changed=changed, sha=weighthash(self.net))


def run_unit_checks(src):
    """Pre-flight verification of Round 2 loss, analytical derivatives, finite differences,
    prior equivalence, parameter counts, and witness rules."""
    # 1. Softplus(beta=2) identity
    xs = torch.tensor([-5.0, -2.0, -0.25, 0.0, 0.25, 2.0, 5.0], dtype=torch.float64)
    assert torch.allclose(F.softplus(xs, beta=BETA_SHARP), F.softplus(BETA_SHARP * xs) / BETA_SHARP, atol=1e-12)

    # 2. Exact derivative benchmarks + finite-difference checks
    eps = 1e-6
    def fd_check(fn, val, expected_grad):
        t = torch.tensor(val, dtype=torch.float64, requires_grad=True)
        y = fn(t)
        y.backward()
        g_auto = float(t.grad.item())
        g_fd = float((fn(torch.tensor(val + eps, dtype=torch.float64)) - fn(torch.tensor(val - eps, dtype=torch.float64))) / (2.0 * eps))
        assert np.isfinite(float(y.item())) and np.isfinite(g_auto)
        assert abs(g_auto - g_fd) < 1e-6, f'FD mismatch: {g_auto} vs {g_fd}'
        assert abs(g_auto - expected_grad) < 1e-4, f'Bench mismatch: {g_auto} vs {expected_grad}'

    l_pos_fn = lambda u: POS_WEIGHT * torch.sigmoid(GAMMA_POS - u)
    l_neg_fn = lambda v: NEG_WEIGHT * F.softplus(v + GAMMA_NEG, beta=BETA_SHARP)
    l_prot_fn = lambda a: PROT_WEIGHT * F.softplus(GAMMA_POS - a, beta=BETA_SHARP)
    fd_check(l_pos_fn, 0.25, -0.5)
    fd_check(l_pos_fn, -4.3, -0.020695)
    fd_check(l_neg_fn, -2.0, 0.043968)
    fd_check(l_neg_fn, 0.0, 0.933689)
    fd_check(l_prot_fn, 0.25, -0.25)
    fd_check(l_prot_fn, -2.0, -0.494513)

    # 3. No-anchor term strictly zero
    sc_l = ScalarLearner()
    dummy_batch = dict(
        zp0=torch.zeros((2, 8), device='cuda'), lp=torch.zeros((2, 8), device='cuda'),
        zn0=torch.zeros((2, 8), device='cuda'), ln=torch.zeros((2, 8), device='cuda'),
        za0=None, la=None, kd=2, kn=2, ka=0,
    )
    _, _, d_noanc = sc_l._objective(dummy_batch)
    assert float(d_noanc['l_prot'].item()) == 0.0

    # 4. Affine prior equivalence and exact parameter counts
    aff = AffineLearner(src)
    hl = BlockLearner(src, 'H')
    with torch.no_grad():
        aff.a.fill_(0.17)
        aff.b.fill_(-0.23)
        s = torch.exp(aff.a).item()
        hl.net.risk_head.weight.copy_(src.risk_head.weight * s)
        hl.net.risk_head.bias.copy_(src.risk_head.bias * s + aff.b)
    assert abs(float(aff.prior().item()) - float(hl.prior().item())) < 1e-6
    assert ScalarLearner().audit()['trainable'] == 1
    assert AffineLearner(src).audit()['trainable'] == 2
    assert sum(p.numel() for _, p, _ in BlockLearner(src, 'H').active) == 65
    assert sum(p.numel() for _, p, _ in BlockLearner(src, 'H_B2').active) == 33537
    assert sum(p.numel() for _, p, _ in BlockLearner(src, 'H_B1').active) == 33537

    # 5. Witness picking guards
    t = np.arange(5000, dtype=np.float64) * 0.001
    down = 4.5
    pm = np.linspace(-2.0, -0.1, len(t))
    pm[500] = 0.5
    picks, has_anc, anc_idx, _ = pick_disruptive(t, down, pm, 500)
    assert not has_anc and anc_idx == -1 and np.all(np.round(1000 * (down - t[picks]), 6) <= 3000.0)
    m_map = {n: np.linspace(-3.0, -0.5, 500) for n in POOL_FP_ORDER}
    f_map = {n: None for n in POOL_FP_ORDER}
    f_map['parent'] = 100
    f_map['H_B2'] = 105
    picks_n, _, _ = pick_normal(t[:500], m_map, f_map)
    assert 100 in picks_n and 105 in picks_n and len(picks_n) == 8


def make_policy_models(src):
    return {
        'scalar': ScalarLearner(),
        'affine': AffineLearner(src),
        'H': BlockLearner(src, 'H'),
        'H_B2': BlockLearner(src, 'H_B2'),
        'H_B1': BlockLearner(src, 'H_B1'),
    }


def main(output):
    torch.set_num_threads(2)
    torch.manual_seed(133)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    ids = data._east360()
    assert sha256(','.join(map(str, ids)).encode()).hexdigest() == ORDER_HASH
    src, ck = backbone.load_source_model()
    cfg = experiments.locked_configs(float(ck['val_threshold_fpr5']))[ARM]
    provenance = contract(cfg)
    assert provenance['source_sha256'] == SOURCE_HASH and cfg.hold_ms == 1
    assert src.cfg == dict(window=128, patch=8, dim=64, heads=4, layers=2, ffn=128)
    src0 = weighthash(src)
    run_unit_checks(src)
    print('Pre-flight unit checks PASSED.', flush=True)

    sc, ss = experiments.source_coords(ck, cfg.align_mode)
    state = engine.InterShotState.from_source(sc, ss, cfg)

    models = {pol: make_policy_models(src) for pol in POLICIES}
    frozen = {pol: {} for pol in POLICIES}
    snap = {pol: {} for pol in POLICIES}
    bank = {pol: {True: [], False: []} for pol in POLICIES}
    last_bag = {pol: None for pol in POLICIES}
    rows = {pol: [] for pol in POLICIES}
    train_log = {pol: [] for pol in POLICIES}

    for turn, sid in enumerate(ids, 1):
        step_stats = {pol: {} for pol in POLICIES}
        donors_map = {pol: None for pol in POLICIES}
        tiers_map = {pol: None for pol in POLICIES}
        batch_sha_map = {pol: None for pol in POLICIES}
        trained_map = {pol: False for pol in POLICIES}

        for pol in POLICIES:
            if bank[pol][True] and bank[pol][False]:
                assert last_bag[pol] is not None
                ps, tp = select_donors(bank[pol][True], last_bag[pol], pol, turn, include_anchor=last_bag[pol].y)
                ns, tn = select_donors(bank[pol][False], last_bag[pol], pol, turn, include_anchor=not last_bag[pol].y)
                donors_map[pol] = [[b.sid for b in ps], [b.sid for b in ns]]
                tiers_map[pol] = [tp, tn]
                batch = build_batch(pol, ps, ns)
                batch_sha_map[pol] = batch['sha']
                trained_map[pol] = True
                for name in LEARNERS:
                    step_stats[pol][name] = models[pol][name].step(batch)
                    assert batch['sha'] == batch_sha_map[pol]
            if turn in (91, 181, 271):
                key = f'freeze_{turn - 1}'
                frozen[pol][key] = deepcopy(models[pol]['H_B2'].net).eval()
                snap[pol][key] = weighthash(frozen[pol][key])

        sig = data.read_signals('EAST', sid)
        t, v, mask = sig['times'], sig['values'], sig['available']
        captured = []
        def native(xx, ma):
            p, z = exact_z(src, xx, ma)
            captured.append(z)
            return p
        pred = engine.run_shot_causal(sid, t, v, mask, native, state, cfg, sc, ss)
        aligned = pred.aligned_features
        z0 = captured[0].astype(np.float64)
        L = logit(pred.threshold_curve)

        valid0 = bool(mask[0, 9] and np.isfinite(v[0, 9]) and abs(float(v[0, 9])) > 0.0)
        ip0 = abs(float(v[0, 9])) if valid0 else None
        mask0 = mask[0].copy()

        pol_margins = {}
        pol_first_idx = {}
        for pol in POLICIES:
            has_support, sup_d, sup_n = check_support_gate(ip0, mask0, bank[pol])
            trained = trained_map[pol]
            margins = {}
            first = {}
            first_idx = {}
            drifts = {}
            seal = sha256(pol.encode() + t.tobytes() + L.tobytes() + bytes([int(has_support)]))

            def issue(name, z_curve):
                m = z_curve.astype(np.float64) - L
                hits = np.flatnonzero(m >= 0.0)
                idx = int(hits[0]) if len(hits) else None
                first_idx[name] = idx
                first[name] = float(t[idx]) if idx is not None else None
                margins[name] = m
                seal.update(name.encode())
                seal.update(m.tobytes())

            issue('parent', z0)
            assert first['parent'] == pred.alarm_time

            raw_z = {}
            for name in LEARNERS:
                m_obj = models[pol][name]
                if not trained:
                    z = z0
                elif isinstance(m_obj, (ScalarLearner, AffineLearner)):
                    z = m_obj.predict_z(z0)
                else:
                    z = m_obj.predict_z(aligned, mask)
                raw_z[name] = z
                d = z - z0
                drifts[name] = [float(d.mean()), float(np.sqrt(np.mean(d * d))), float(np.max(np.abs(d)))]
                # Ungated primary/ladder issue for all 5 learners
                issue(name, z)

            # Passive diagnostics (never contribute to witness pool)
            issue('H_B2_gated', raw_z['H_B2'] if (trained and has_support) else z0)
            if trained:
                rms_h = step_stats[pol]['H']['past_rms_delta']
                rms_b2 = step_stats[pol]['H_B2']['past_rms_delta']
                goal = min(rms_h, rms_b2)
                for name, rms_val in (('H', rms_h), ('H_B2', rms_b2)):
                    fac = min(1.0, goal / rms_val) if rms_val > 0 else 1.0
                    issue(name + '_dose', z0 + fac * (raw_z[name] - z0))
                    issue(name + '_bias', z0 + step_stats[pol][name]['past_mean_delta'])
            else:
                for name in ('H', 'H_B2'):
                    issue(name + '_dose', z0)
                    issue(name + '_bias', z0)

            if turn > 270:
                for key, fnet in frozen[pol].items():
                    fz = exact_z(fnet, aligned, mask)[1].astype(np.float64)
                    issue(key, fz)

            pol_margins[pol] = margins
            pol_first_idx[pol] = first_idx
            rows[pol].append(dict(
                rank=turn, shot=sid, gate=bool(has_support), support=[sup_d, sup_n],
                first=first, pre_reveal_sha=seal.hexdigest(), drift=drifts,
            ))

        # Reveal outcome strictly AFTER all arms of both policies are sealed
        y, down = data.read_outcome('EAST', sid)
        elig = np.round(1000.0 * (down - t), 6) > 30.0 if y else np.ones(len(t), bool)
        assert elig.any()

        for pol in POLICIES:
            margins = pol_margins[pol]
            first_idx = pol_first_idx[pol]
            rows[pol][-1].update(down=down, peak={n: float(m[elig].max()) for n, m in margins.items()})
            if y:
                picks, has_anc, anc_idx, key_age_ms = pick_disruptive(t, down, margins['parent'], first_idx['parent'])
                witness_sources = ['weak_grid'] * 6 + ['extra_30_3000'] * 2
                if has_anc:
                    ax = windows(aligned, np.array([anc_idx]))[0]
                    aa = windows(mask, np.array([anc_idx]))[0].astype(bool)
                    aline = float(L[anc_idx])
                    az0 = float(z0[anc_idx])
                else:
                    ax = np.zeros((128, 23), dtype=np.float32)
                    aa = np.zeros((128, 23), dtype=bool)
                    aline = az0 = 0.0
            else:
                m_contrib = {n: margins[n] for n in POOL_CONTRIBUTORS}
                f_contrib = {n: first_idx[n] for n in POOL_CONTRIBUTORS}
                picks, witness_sources, key_age_ms = pick_normal(t, m_contrib, f_contrib)
                has_anc, anc_idx = False, -1
                ax = np.zeros((128, 23), dtype=np.float32)
                aa = np.zeros((128, 23), dtype=bool)
                aline = az0 = 0.0

            xp = windows(aligned, picks)
            ap = windows(mask, picks).astype(bool)
            key_cov = float(ap.mean())
            bag = Bag(
                sid=sid, y=bool(y), picks=picks, x=xp, a=ap, line=L[picks].copy(), z0=z0[picks].copy(),
                has_anchor=has_anc, anchor_x=ax, anchor_a=aa, anchor_line=aline, anchor_z0=az0,
                anchor_idx=anc_idx, ip0=ip0 if ip0 is not None else -1.0, mask0=mask0,
                key_age_ms=key_age_ms, key_cov=key_cov,
            )
            bank[pol][bool(y)].append(bag)
            last_bag[pol] = bag
            train_log[pol].append(dict(
                for_shot=sid, donors=donors_map[pol], tiers=tiers_map[pol],
                batch_sha256=batch_sha_map[pol],
                gate=rows[pol][-1]['gate'], support=rows[pol][-1]['support'],
                after_reveal_indices=picks, anchor_idx=anc_idx if has_anc else None,
                witness_sources=witness_sources, key_age_ms=round(key_age_ms, 3),
                key_cov=round(key_cov, 5), stats=step_stats[pol],
            ))

        engine.reflect_and_update(pred, v, mask, y, down, state, cfg, sc, ss)
        if turn % 90 == 0:
            print(f'{turn}/360 sealed; seen D/N {len(bank["age_only"][True])}/{len(bank["age_only"][False])}', flush=True)

    # Verify exact parent fidelity & untouched frozen parameters
    ref = json.loads(Path(__file__).with_name('temporal_depth.json').read_text())
    for pol in POLICIES:
        for r, rr in zip(rows[pol], ref['ledger'], strict=True):
            assert (r['shot'], r['down'], r['first']['parent']) == (rr['shot'], rr['down'], rr['first']['parent'])
    assert pack(state) == json.loads(Path(__file__).with_name('intershot360.json').read_text())['checkpoint_states']['360']['old_joint']
    assert src0 == weighthash(src)
    for pol in POLICIES:
        assert all(weighthash(frozen[pol][k]) == h for k, h in snap[pol].items())

    pairs = [
        ('parent', 'scalar'), ('parent', 'affine'), ('parent', 'H'),
        ('parent', 'H_B2'), ('parent', 'H_B1'), ('parent', 'H_B2_gated'),
        ('scalar', 'H'), ('affine', 'H'),
        ('scalar', 'H_B2'), ('affine', 'H_B2'), ('H', 'H_B2'), ('H_B1', 'H_B2'),
        ('H_dose', 'H_B2_dose'), ('H_B2_bias', 'H_B2'), ('H_B2', 'H_B2_gated'),
    ]
    policies_out = {}
    for pol in POLICIES:
        names = list(rows[pol][0]['first'])
        audit = {}
        for n in LEARNERS:
            m_obj = models[pol][n]
            audit[n] = m_obj.audit() if isinstance(m_obj, (ScalarLearner, AffineLearner)) else m_obj.audit(src)
        gate_blocks = [sum(r['gate'] for r in rows[pol][i:i + 90]) for i in range(0, 360, 90)]
        policies_out[pol] = dict(
            policy=pol, role=ROLES[pol],
            pool_contributors=list(POOL_CONTRIBUTORS),
            training_steps=sum(u['donors'] is not None for u in train_log[pol]),
            gate_open_total=sum(gate_blocks), gate_open_blocks=gate_blocks,
            audit=audit, snapshots=snap[pol],
            all360=report(rows[pol], names),
            blocks=[report(rows[pol][i:i + 90], names) for i in range(0, 360, 90)],
            suffix=report(rows[pol][270:], ['parent', 'scalar', 'affine', 'H', 'H_B2', 'H_B1', 'H_B2_gated', *snap[pol]]),
            paired={a + '__' + b: flips(rows[pol], a, b) for a, b in pairs},
            suffix_flips={
                'vs_H_B2': {k: flips(rows[pol][270:], k, 'H_B2') for k in snap[pol]},
                'vs_parent': {k: flips(rows[pol][270:], 'parent', k) for k in ('H_B2', *snap[pol])},
            },
            training=train_log[pol], ledger=rows[pol],
        )

    # Cross-policy comparison (paired on identical 360 shots)
    cross_rows = []
    for ra, ro in zip(rows['age_only'], rows['regime_old'], strict=True):
        assert ra['shot'] == ro['shot'] and ra['down'] == ro['down']
        first_c = {}
        for n in LEARNERS:
            first_c['age_' + n] = ra['first'][n]
            first_c['old_' + n] = ro['first'][n]
        cross_rows.append(dict(shot=ra['shot'], down=ra['down'], first=first_c))
    cross_flips = {n: flips(cross_rows, 'old_' + n, 'age_' + n) for n in LEARNERS}

    result = dict(
        contract=provenance, order=ORDER_HASH, script=digest(__file__), source_parameters=src0,
        round1_provenance=dict(
            script_sha256='a65b7cd510e2bdd51945969152772e05e42eab391982a320c182cb327384132f',
            json_sha256='44f0d2c6263a81296b1795b476a063ef14a6fd188ba9686046034f527c38972e',
            verify_sha256='93bde5e6ebc9112893e0b3c39ec4c7e94872893f0963c19613affdf2b3100b99',
        ),
        hyperparams=dict(
            step_cap=STEP_CAP, lam_prior=LAM_PRIOR,
            pos_weight=POS_WEIGHT, neg_weight=NEG_WEIGHT, prot_weight=PROT_WEIGHT,
            gamma_pos=GAMMA_POS, gamma_neg=GAMMA_NEG, beta_sharp=BETA_SHARP,
            log_ip_tol=LOG_IP_TOL, log_age_tol=LOG_AGE_TOL, cov_tol=COV_TOL,
        ),
        policies=policies_out,
        cross_policy_flips_old_to_age=cross_flips,
    )
    dump(output, result)
    for pol in POLICIES:
        print(f'\n=== POLICY: {pol} ({ROLES[pol]}) ===', flush=True)
        for n in ('parent', 'scalar', 'affine', 'H', 'H_B2', 'H_B1', 'H_B2_gated', 'H_B2_bias'):
            s = result['policies'][pol]['all360'][n]
            c = s['counts']
            b = s['timely_lead_bins']
            print(f"  {n:12s} TP={c['TP_timely']:3d} (<=3s:{b[0]+b[1]:3d}, >3s:{b[2]:2d}) "
                  f"TARDY={c['TARDY']:2d} MISS={c['MISS']:2d} FP={c['FP']:2d} | ph20={s['posthoc'][20]}", flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
