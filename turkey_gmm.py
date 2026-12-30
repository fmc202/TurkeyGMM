"""Regional ASK14 and nonergodic spectral acceleration for Türkiye.

Rrup is the rupture distance (km). Zhyp is the hypocentral depth (km), not Ztor.
"""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

_FOLDER = Path(__file__).resolve().parent / "parameters"


def _table(name):
    with (_FOLDER / (name + ".csv")).open(newline="") as stream:
        return {float(row["period"]): {k: float(v) for k, v in row.items()}
                for row in csv.DictReader(stream)}


_ERG = _table("ergodic")
_NON = _table("nonergodic")
PERIODS = tuple(_ERG)


def _period(period):
    t = float(period)
    if t not in PERIODS:
        raise ValueError(f"Choose one period in seconds from {PERIODS}")
    return t


@lru_cache(maxsize=2)
def _spatial(t):
    name = "sa" + format(t, "g").replace(".", "_") + "s.npz"
    with np.load(_FOLDER / name, allow_pickle=False) as data:
        return dict(data)


def _inputs(*values):
    arrays = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in values))
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError("Inputs must be finite.")
    if np.any(arrays[1] < 0) or np.any(arrays[2] <= 0) or np.any(arrays[3] < 0):
        raise ValueError("Rrup and Zhyp must be nonnegative and Vs30 positive.")
    return arrays


def _backbone(p, M, Rrup, Vs30, Zhyp):
    m1, m2 = p["m1"], p["m2"]
    h = p["c4"] - (p["c4"] - 1) * np.clip(5 - M, 0, 1)
    log_r = np.log(np.hypot(Rrup, h))
    m = np.maximum(M, m2)
    slope = np.where(M < m1, p["a4"], p["a5"])
    small = np.minimum(M - m2, 0)
    magnitude = (slope * (m - m1) + p["a8"] * (8.5 - m)**2
                 + p["a6"] * small + p["a7"] * small**2
                 + (p["a2"] + p["a3"] * (m - m1)) * log_r)
    rock = (p["a1"] + magnitude + p["a17"] * Rrup
            + p["a15"] * np.clip(Zhyp / 20, 0, 1))
    a, b, n, c = p["a10"], p["b"], p["n"], p["c"]
    v1, vl = p["V1"], p["V_lin"]
    sa1180 = np.exp(rock + (a + b*n) * np.log(min(1180, v1) / vl))
    ratio = np.minimum(Vs30, v1) / vl
    linear = (a + b*n) * np.log(ratio)
    nonlinear = a*np.log(ratio) + b*(np.log(sa1180 + c*ratio**n) - np.log(sa1180 + c))
    return rock + np.where(Vs30 >= vl, linear, nonlinear)


def ergodic(period, M, Rrup, Vs30, Zhyp):
    """Return median SA (g), tau and phi (natural log units). Distances in km."""
    p = _ERG[_period(period)]
    ln_sa = _backbone(p, *_inputs(M, Rrup, Vs30, Zhyp))
    return np.exp(ln_sa), p["tau"], p["phi"]


def _effect(kind, p, data, lon, lat, ids):
    if ids is not None:
        lookup = dict(zip(data[kind + "_id"], data[kind + "_mean"]))
        try:
            return np.array([lookup[key] for key in np.broadcast_to(ids, lon.shape)])
        except KeyError as exc:
            raise ValueError(f"Unknown {kind} ID {exc}. Omit IDs for new locations.") from exc
    x, y, weights = data[kind].T
    distance = np.hypot(lon[:, None] - x, lat[:, None] - y)
    return p[kind + "_variance"] * (np.exp(-distance / (2*p[kind + "_length_deg"])) @ weights)


def _cell(data, ex, ey, sx, sy, distance):
    # Split the straight line at grid crossings. Scale each fraction by Rrup.
    x, y = data["lon_edges"], data["lat_edges"]
    if not (x[0] <= ex <= x[-1] and x[0] <= sx <= x[-1]
            and y[0] <= ey <= y[-1] and y[0] <= sy <= y[-1]):
        raise ValueError("Both endpoints must lie inside the cell grid.")
    dx, dy = sx - ex, sy - ey
    cuts = [0., 1.]
    if dx:
        cuts.extend((x[1:-1] - ex) / dx)
    if dy:
        cuts.extend((y[1:-1] - ey) / dy)
    t = np.sort(np.clip(cuts, 0, 1))
    mid = (t[1:] + t[:-1]) / 2
    i = np.clip(np.searchsorted(x, ex + dx*mid, side="right") - 1, 0, len(x)-2)
    j = np.clip(np.searchsorted(y, ey + dy*mid, side="right") - 1, 0, len(y)-2)
    return distance * (np.diff(t) @ data["cell"][j, i])


def _velocity(p, paths, ex, ey, sx, sy, r):
    x, y, a, b, dist, weights = paths.T
    dx, dy = ex - sx, ey - sy
    u, v = a - x, b - y
    norm = np.sqrt(dx*dx + dy*dy)
    if np.any(norm == 0):
        raise ValueError("The velocity kernel needs distinct epicenter and station coordinates.")
    cosine = (dx*u + dy*v) / (norm * np.sqrt(u*u + v*v))
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    lat1, lat2 = np.radians(sy), np.radians(y)
    h = (np.sin((lat1-lat2)/2)**2 + np.cos(lat1)*np.cos(lat2)
         * np.sin((np.radians(sx)-np.radians(x))/2)**2)
    h = np.clip(h, 0, 1)
    separation = 2 * 6373 * np.arctan2(np.sqrt(h), np.sqrt(1-h))
    kernel = np.exp(-separation/p["rho-ss"] - angle/p["rho-theta"]
                    - np.abs(r-dist)/p["rho-rrup"])
    return p["signal-sigma"]**2 * (kernel @ weights)


def nonergodic(period, M, Rrup, Vs30, Zhyp, EpiLon, EpiLat, STLon, STLat,
               *, eqid=None, stid=None):
    """Return median SA (g), tau and phi. Optional IDs reuse saved effects."""
    t = _period(period)
    p, data = _NON[t], _spatial(t)
    args = _inputs(M, Rrup, Vs30, Zhyp, EpiLon, EpiLat, STLon, STLat)
    ln_sa = _backbone(_ERG[t], *args[:4])
    shape = ln_sa.shape
    ids = [None if k is None else np.broadcast_to(k, shape).ravel() for k in (eqid, stid)]
    result = ln_sa.flatten()
    for start in range(0, result.size, 32):
        s = slice(start, start+32)
        r, ex, ey, sx, sy = (args[i].ravel()[s] for i in (1, 4, 5, 6, 7))
        eq, st = (None if k is None else k[s] for k in ids)
        source = _effect("src", p, data, ex, ey, eq)
        site = _effect("site", p, data, sx, sy, st)
        q = np.array([_cell(data, *row) for row in zip(ex, ey, sx, sy, r)])
        velocity = _velocity(p, data["velocity"], *(z[:, None] for z in (ex, ey, sx, sy, r)))
        result[s] += source + site + p["intercept"] + q + velocity
    return np.exp(result.reshape(shape)), p["tau"], p["phi"]
