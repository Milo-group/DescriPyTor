"""Exact cone angle (Bilbrey 2013) from an apex atom, without morfeus.

A port of feature_explorer/vbur.js ``coneAngle``, which the 3D view draws: the smallest cone from the
apex that holds every atom's own tangent cone, found by minimising max_i(angle(u, m_i) + asin(r_i/d_i))
over the axis u (a 4000-point sweep of the sphere, then Nelder-Mead from the 12 best starts). The
objective has kinks, so a gradient or coordinate search stalls short of the minimum.
Matches morfeus.ConeAngle to 0.01 deg on the gate fixtures (tests/test_cone_angle.py).
"""
import numpy as np

# CRC radii, morfeus.ConeAngle's default (radii_type="crc"); vbur.js CONE_VDW
CONE_VDW = {"H": 1.10, "B": 1.92, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "Si": 2.10, "P": 1.80,
            "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98, "Ni": 1.97, "Cu": 1.96, "Pd": 2.10, "Au": 2.14}


def _nelder(f, p0):
    """2-D Nelder-Mead with the standard coefficients, as in vbur.js."""
    S = [(f(p), p) for p in (p0, (p0[0] + 0.08, p0[1]), (p0[0], p0[1] + 0.08))]
    for _ in range(600):
        S.sort(key=lambda s: s[0])
        lo, mid, hi = S
        if abs(hi[0] - lo[0]) < 1e-14:
            break
        c = ((lo[1][0] + mid[1][0]) / 2, (lo[1][1] + mid[1][1]) / 2)
        move = lambda t: (c[0] + t * (c[0] - hi[1][0]), c[1] + t * (c[1] - hi[1][1]))  # noqa: E731
        r = move(1)
        fr = f(r)
        if fr < lo[0]:
            e = move(2)
            fe = f(e)
            S[2] = (fe, e) if fe < fr else (fr, r)
        elif fr < mid[0]:
            S[2] = (fr, r)
        else:
            q = move(-0.5)
            fq = f(q)
            if fq < hi[0]:
                S[2] = (fq, q)
            else:
                S = [(f(z), z) for z in (((p[0] + lo[1][0]) / 2, (p[1] + lo[1][1]) / 2) for _, p in S)]
    S.sort(key=lambda s: s[0])
    return S[0]


def cone_angle(symbols, coords, apex):
    """Cone angle in degrees from atom ``apex`` (1-based) over every other atom.

    Raises ValueError when the apex sits inside another atom's sphere (a carbon with its
    neighbours, say); morfeus refuses those too.
    """
    X = np.asarray(coords, dtype=float)
    A = X[apex - 1]
    idx = [i for i in range(len(X)) if i != apex - 1]
    v = X[idx] - A
    d = np.linalg.norm(v, axis=1)
    r = np.array([CONE_VDW.get(symbols[i], 1.7) for i in idx])
    inside = [idx[k] + 1 for k in np.flatnonzero(d <= r)]
    if inside:
        raise ValueError(f"the apex {apex} sits inside the sphere of atom(s) {inside}")
    m = v / d[:, None]
    beta = np.arcsin(r / d)

    def f(p):
        u = np.array([np.sin(p[0]) * np.cos(p[1]), np.sin(p[0]) * np.sin(p[1]), np.cos(p[0])])
        return float(np.max(np.arccos(np.clip(m @ u, -1, 1)) + beta))

    n = 4000
    k = np.arange(n) + 0.5
    th = np.arccos(1 - 2 * k / n)
    ph = (np.pi * (1 + np.sqrt(5)) * k) % (2 * np.pi)
    U = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=1)
    vals = np.max(np.arccos(np.clip(U @ m.T, -1, 1)) + beta, axis=1)
    order = np.argsort(vals, kind="stable")
    best = vals[order[0]]
    for i in order[:12]:
        fv, _ = _nelder(f, (th[i], ph[i]))
        best = min(best, fv)
    return float(np.degrees(2 * best))
