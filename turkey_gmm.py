"""Regional ASK14 and nonergodic spectral acceleration for Türkiye.

Rrup is the closest distance to the rupture surface (km), not Repi.
Zhyp is the hypocentral depth (km), not Ztor.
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


@lru_cache(maxsize=4)
def _spatial(t, folder="."):
    name = "sa" + format(t, "g").replace(".", "_") + "s.npz"
    with np.load(_FOLDER / folder / name, allow_pickle=False) as data:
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


def _cell_segments(data, ex, ey, sx, sy, distance):
    # Return the row, column and length (km) of each path segment.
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
    return j, i, distance * np.diff(t)


def _cell(data, *path):
    j, i, length = _cell_segments(data, *path)
    return length @ data["cell"][j, i]


def _velocity_kernel(p, paths, ex, ey, sx, sy, r):
    x, y, a, b, dist = paths.T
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
    return p["signal-sigma"]**2 * np.exp(-separation/p["rho-ss"] - angle/p["rho-theta"]
                                         - np.abs(r-dist)/p["rho-rrup"])


def _velocity(p, paths, *path):
    return _velocity_kernel(p, paths[:, :5], *path) @ paths[:, 5]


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


def _draw_gp(rng, mean, K_new, K_cross, K_train, noise, n):
    """Draw jointly from a GP posterior, excluding the observation noise."""
    K_train = K_train + noise * np.eye(len(K_train))
    cov = K_new - K_cross @ np.linalg.solve(K_train, K_cross.T)
    # The eigendecomposition allows repeated locations (singular covariance).
    value, vector = np.linalg.eigh((cov + cov.T) / 2)
    z = rng.standard_normal((n, len(mean)))
    return mean + (z * np.sqrt(np.clip(value, 0, None))) @ vector.T


def _draw_effect(rng, kind, p, data, lon, lat, n):
    x, y, weights = data[kind].T

    def kernel(x1, y1, x2, y2):
        distance = np.hypot(x1[:, None] - x2, y1[:, None] - y2)
        return p[kind + "_variance"] * np.exp(-distance / (2*p[kind + "_length_deg"]))

    K_cross = kernel(lon, lat, x, y)
    return _draw_gp(rng, K_cross @ weights, kernel(lon, lat, lon, lat), K_cross,
                    kernel(x, y, x, y), p[kind + "_noise_variance"], n)


def _draw_velocity(rng, p, data, ex, ey, sx, sy, r, n, neighbors=300, max_train=5000):
    # The mean uses all training paths. The covariance uses the training paths
    # most correlated with each scenario, which slightly overstates the variance.
    train, weights = data["velocity"][:, :5], data["velocity"][:, 5]
    new = np.column_stack([sx, sy, ex, ey, r])

    def kernel(a, b):
        x, y, u, v, d = a.T[:, :, None]
        return _velocity_kernel(p, b, u, v, x, y, d)

    K_cross = np.vstack([kernel(row[None], train) for row in new])
    rank = np.full(len(train), len(train))
    for row in K_cross:
        order = np.argsort(-row)[:neighbors]
        rank[order] = np.minimum(rank[order], np.arange(len(order)))
    near = np.argsort(rank, kind="stable")[:min(np.sum(rank < neighbors), max_train)]
    return _draw_gp(rng, K_cross @ weights, kernel(new, new), K_cross[:, near],
                    kernel(train[near], train[near]), p["nugget-sigma"]**2, n)


def _draw_cell(rng, t, data, paths, n):
    # Use one joint posterior draw for all paths in a realization.
    post = _spatial(t, "cell_draws")
    total = len(post["intercept"])
    rows = rng.permutation(total)[:n] if n <= total else rng.integers(total, size=n)
    # Cells without training paths follow the prior N(0, sigma), truncated at -a17.
    upper = -_ERG[t]["a17"]
    sigma = np.broadcast_to(post["sigma"][rows, None, None], (n, *data["cell"].shape))
    cell = rng.normal(0, sigma)
    while np.any(bad := cell > upper):
        cell[bad] = rng.normal(0, sigma[bad])
    cell[:, data["occupied"]] = post["cell"][rows]
    result = np.empty((n, len(paths)))
    for k, path in enumerate(paths):
        j, i, length = _cell_segments(data, *path)
        result[:, k] = post["intercept"][rows] + cell[:, j, i] @ length
    return result


def sample_nonergodic(period, M, Rrup, Vs30, Zhyp, EpiLon, EpiLat, STLon, STLat,
                      *, n_samples=500, seed=None):
    """Draw spatially correlated realizations of the nonergodic median.

    Return SA (g) and a dictionary with the source, site, cell and velocity
    terms (natural log units). Each array has shape (n_samples, *input shape).
    All scenarios in one call are sampled jointly. Different calls and periods
    are independent.
    """
    t = _period(period)
    p, data = _NON[t], _spatial(t)
    args = _inputs(M, Rrup, Vs30, Zhyp, EpiLon, EpiLat, STLon, STLat)
    shape = args[0].shape
    r, ex, ey, sx, sy = (args[i].ravel() for i in (1, 4, 5, 6, 7))
    rng = np.random.default_rng(seed)
    terms = {
        "source": _draw_effect(rng, "src", p, data, ex, ey, n_samples),
        "site": _draw_effect(rng, "site", p, data, sx, sy, n_samples),
        "cell": _draw_cell(rng, t, data, list(zip(ex, ey, sx, sy, r)), n_samples),
        "velocity": _draw_velocity(rng, p, data, ex, ey, sx, sy, r, n_samples),
    }
    terms = {name: value.reshape(n_samples, *shape) for name, value in terms.items()}
    return np.exp(_backbone(_ERG[t], *args[:4]) + sum(terms.values())), terms
