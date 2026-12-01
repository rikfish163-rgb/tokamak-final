"""Trailing evidence and shot-boundary calibrated thresholds."""
import math
from collections import deque
from dataclasses import asdict, dataclass
from decimal import Decimal

import numpy as np

SENTINEL = -10000.0


def is_timely(time, down):
    """One decimal clock predicate for ranking and actual first alarms."""
    return (
        time is not None
        and down is not None
        and Decimal(str(down)) - Decimal(str(time)) > Decimal("0.030")
    )


def classify(first, down):
    if down is None:
        return ("FP" if first is not None else "TN"), None
    if first is None or Decimal(str(first)) > Decimal(str(down)):
        return "Miss", None
    lead = float((Decimal(str(down)) - Decimal(str(first))) * 1000)
    if is_timely(first, down):
        return ("Near" if lead <= 3000 else "Early"), lead
    return "Late", lead


def eligible_mask(times, down):
    return np.array([down is None or is_timely(float(t), down) for t in times])


def band(ip):
    return "unknown" if not np.isfinite(ip) else ("low" if abs(ip) < 350000 else "high")


@dataclass(frozen=True)
class EvidenceConfig:
    kind: str = "two"
    tau_ms: float = 25.0
    drift: float = 0.25
    confirm_ms: float = 0.0

    @property
    def name(self):
        return (
            "two"
            if self.kind == "two"
            else f"{self.kind}_tau{self.tau_ms:g}_d{self.drift:g}_w{self.confirm_ms:g}"
        )

    def serialize(self):
        return asdict(self)


def candidates():
    return [EvidenceConfig()] + [
        EvidenceConfig(kind, tau, drift, window)
        for kind, tau, drift in (
            ("ema", 25, 0.25),
            ("ema", 50, 0.25),
            ("cusum", 25, 0.25),
            ("cusum", 25, 0.5),
        )
        for window in (15, 25, 40)
    ]


class Evidence:
    """No current/future label, duration, absolute clock or shot ID enters risk."""

    def __init__(self, config, baseline=0.0):
        self.config = config
        self.baseline = float(baseline)
        self.previous_time = self.previous_score = self.start = None
        self.state = 0.0
        self.window = deque()
        self.minimum = deque()

    def push(self, time, score):
        if not np.isfinite(time):
            raise ValueError("invalid clock")
        if not np.isfinite(score):
            raise ValueError("nonfinite model output")
        if self.previous_time is not None and time <= self.previous_time:
            raise ValueError("nonincreasing evidence clock")
        if self.config.kind == "two":
            emitted = SENTINEL if self.previous_score is None else min(score, self.previous_score)
        else:
            dt = 0.0 if self.previous_time is None else time - self.previous_time
            if self.config.kind == "ema":
                decay = math.exp(-dt * 1000 / self.config.tau_ms)
                self.state = decay * self.state + (1 - decay) * max(0.0, score - self.baseline)
            elif self.config.kind == "cusum":
                self.state = max(
                    0.0,
                    self.state + dt * 1000 / self.config.tau_ms
                    * (score - self.baseline - self.config.drift),
                )
            else:
                raise ValueError("unknown accumulator")
            if self.start is None:
                self.start = time
            self.window.append((time, self.state))
            while self.minimum and self.minimum[-1][1] >= self.state:
                self.minimum.pop()
            self.minimum.append((time, self.state))
            boundary = time - self.config.confirm_ms / 1000
            # Retain the immediately preceding endpoint: no confirmation backdating.
            while len(self.window) > 1 and self.window[1][0] <= boundary + 1e-12:
                expired = self.window.popleft()
                if self.minimum and self.minimum[0] == expired:
                    self.minimum.popleft()
            emitted = (
                SENTINEL
                if time - self.start + 1e-12 < self.config.confirm_ms / 1000
                else self.minimum[0][1]
            )
        self.previous_time, self.previous_score = time, float(score)
        return float(emitted)

    def batch(self, times, scores):
        return np.array([self.push(float(t), float(z)) for t, z in zip(times, scores, strict=True)])


def conformal(values, alpha):
    if not values:
        return math.inf
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    if rank > len(values):
        return math.inf
    return float(np.nextafter(np.sort(values)[rank - 1], math.inf))


class Calibration:
    """Each revealed normal contributes exactly one emitted whole-shot peak."""

    def __init__(self, source_peaks, mode="causal"):
        self.source_peaks = list(map(float, source_peaks))
        self.mode = mode
        self.normals = []
        self.bands = {"low": [], "high": []}
        self.source_lines = {a: conformal(self.source_peaks, a) for a in (0.08, 0.05)}

    def lock(self):
        result = {}
        for alpha in (0.08, 0.05):
            global_line = (
                self.source_lines[alpha]
                if self.mode == "fixed" or not self.normals
                else conformal(self.normals, alpha)
            )
            lines = {"unknown": global_line, "low": global_line, "high": global_line}
            if self.mode == "band":
                for key, values in self.bands.items():
                    if len(values) >= 24 and np.isfinite(global_line):
                        local = conformal(values, alpha)
                        weight = len(values) / (len(values) + 24)
                        lines[key] = max(global_line, (1 - weight) * global_line + weight * local)
            result[alpha] = lines
        return result

    def reveal(self, peak, down, first_band):
        if down is None:
            self.normals.append(float(peak))
            if first_band in self.bands:
                self.bands[first_band].append(float(peak))


def decide(times, evidence, ips, lines):
    thresholds = np.array([lines[band(ip)] for ip in ips])
    hits = np.flatnonzero(evidence >= thresholds)
    return (float(times[hits[0]]) if len(hits) else None), thresholds
