"""Shot-boundary calibration; no current outcome enters lock or decide."""
import math
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, Decimal

import numpy as np

RULES = ("full_hist", "win64", "win96", "exp_decay")
ALPHAS = (.08, .05)
SENTINEL = -10000.


def timely(time, down):
    return (time is not None and down is not None
            and Decimal(str(down)) - Decimal(str(time)) > Decimal(".030"))


def mask(times, down):
    return np.array([down is None or timely(float(t), down) for t in times])


def order_rank(n, alpha):
    return int(((Decimal(n) + 1) * (1 - Decimal(str(alpha)))).to_integral_value(
        rounding=ROUND_CEILING))


def conformal(values, alpha):
    k = order_rank(len(values), alpha)
    if not values or k > len(values):
        return math.inf
    return float(np.nextafter(np.sort(values)[k - 1], math.inf))


def first_time(times, scores, line):
    hits = np.flatnonzero(scores >= line)
    return float(times[hits[0]]) if len(hits) else None


@dataclass
class Calibration:
    rule: str
    source: list
    normals: list = field(default_factory=list)

    def __post_init__(self):
        if self.rule not in RULES or not self.source:
            raise ValueError("unknown rule or empty source calibration")

    def lock(self, rank, alpha):
        if any(r >= rank for r, _ in self.normals):
            raise ValueError("current/future normal in calibration")
        values = self.normals
        if self.rule in ("win64", "win96"):
            values = values[-int(self.rule[3:]):]
        peaks = [v for _, v in values]
        cold = len(self.normals) < 20
        if cold:
            return {"line": conformal(self.source, alpha), "n_normal": len(peaks),
                    "n_effective": float(len(peaks)), "order_rank": None,
                    "cold_start": True, "calibration_n": len(self.source)}
        if self.rule != "exp_decay":
            return {"line": conformal(peaks, alpha), "n_normal": len(peaks),
                    "n_effective": float(len(peaks)), "order_rank": order_rank(len(peaks), alpha),
                    "cold_start": False, "calibration_n": len(peaks)}
        weights = np.exp2(-(rank - np.array([r for r, _ in values])) / 48.)
        effective = float(weights.sum() ** 2 / np.square(weights).sum())
        n = math.floor(effective)
        k = order_rank(n, alpha)
        # ESS-based finite-rank probability, then weighted CDF inversion.
        # This is a drift heuristic, not exchangeable conformal coverage.
        order = np.argsort(peaks, kind="stable")
        q = k / n if k <= n else math.inf
        ix = int(np.searchsorted(np.cumsum(weights[order]), weights.sum() * q))
        line = math.inf if ix >= len(peaks) else float(np.nextafter(
            np.asarray(peaks)[order[ix]], math.inf))
        return {"line": line, "n_normal": len(peaks), "n_effective": effective,
                "order_rank": k, "cold_start": False, "calibration_n": n}

    def reveal(self, rank, peak, down):
        if not np.isfinite(peak):
            raise ValueError("nonfinite emitted peak")
        if self.normals and rank <= self.normals[-1][0]:
            raise ValueError("nonincreasing revelation rank")
        if down is None:
            self.normals.append((rank, float(peak)))
