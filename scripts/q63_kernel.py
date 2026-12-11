# Extracted from build_evidence.py for portable use. See manifests/code_origins.csv.
import numpy as np

# Historical key name: these fixed values are kernel sharpness beta, not fitted temperatures.
cfg = {"temperatures": [1, 5, 10]}


def kernel_totals(sim, allow):
    """Return unnormalized kernel mass at each scale for each query row."""
    # Same float32 weight accumulation as the retained T6 feature builder.
    return np.column_stack([
        (np.exp(beta * (sim - 1)) * allow).sum(axis=1)
        for beta in cfg["temperatures"]
    ])


def fit_scaler(raw, fit_count):
    mean = raw[:fit_count].mean(axis=0)
    scale = raw[:fit_count].std(axis=0)
    scale[scale < 1e-12] = 1
    return mean, scale


def select_top_events(tokens, mask, fact_rows, sim, allow, labels, rows, side):
    """Select the same admissible events for all three Top32 readouts."""
    one = np.eye(4, dtype=np.float32)[labels]
    for i in range(len(sim)):
        legal = np.flatnonzero(allow[i])
        # Incident fit rows are ordered; ties retain that order.
        take = legal[np.argsort(-sim[i, legal], kind="stable")[:32]]
        size = len(take)
        tokens[i, :size, :4] = one[take]
        tokens[i, :size, 4] = sim[i, take]
        tokens[i, :size, 5] = side
        mask[i, :size] = True
        fact_rows[i, :size] = rows[take]


def summarize_top_events(tokens, mask, degree):
    """Compute Q63 from selected tokens using the original per-query reduction."""
    by_side = []
    for side in range(2):
        n = len(tokens)
        q = np.zeros((n, 3, 4))
        s = np.zeros_like(q)
        ess = np.zeros((n, 3))
        ent = np.zeros_like(ess)
        for start in range(0, n, 4096):
            sl = slice(start, start + 4096)
            valid = mask[sl, side]
            cosines = tokens[sl, side, :, 4]
            one = tokens[sl, side, :, :4].astype(float)
            counts = (one * valid[..., None]).sum(1)
            for j, beta in enumerate(cfg["temperatures"]):
                weights = np.exp(beta * (cosines - 1)) * valid
                total = weights.sum(1)
                mass = np.einsum("nk,nkl->nl", weights, one)
                q[sl, j] = mass / total.clip(1e-30)[:, None]
                s[sl, j] = mass / counts.clip(1)
                ess[sl, j] = np.log1p(total**2 / (weights * weights).sum(1).clip(1e-30))
                ent[sl, j] = -(q[sl, j] * np.log(q[sl, j].clip(1e-30))).sum(1)
        by_side.append((q, s, ess, ent))
    left, right = by_side
    midpoint = 0.5 * (left[0] + right[0])
    js = 0.5 * sum(
        (q * (np.log(q.clip(1e-30)) - np.log(midpoint.clip(1e-30)))).sum(2)
        for q in (left[0], right[0])
    )
    js[(degree == 0).any(1)] = 0
    return np.c_[left[0].reshape(-1, 12), right[0].reshape(-1, 12),
                 left[1].reshape(-1, 12), right[1].reshape(-1, 12),
                 left[2], right[2], left[3], right[3], js]


def summarize(sim, allow, labels):
    """Summarize one endpoint side before any fit-only standardization.

    sim: (n_queries, n_events) cosines; allow: matching admissibility mask.
    labels: (n_events,) integers in query-direction order [=, >, <, ~].
    Return counts (n_queries, 4), Q and S (n_queries, 3, 4),
    log(1+ESS) and entropy (n_queries, 3), for beta=1,5,10.
    Q divides type mass by all-type mass; S divides by that type's count.
    An empty admissible neighbourhood returns zero raw summaries.
    """
    one = np.eye(4)[labels]
    counts = allow @ one
    qs = []
    strength = []
    ess = []
    ent = []
    for beta in cfg["temperatures"]:
        w = np.exp(beta * (sim - 1)) * allow
        total = w.sum(1)
        mass = w @ one
        q = mass / total.clip(1e-30)[:, None]
        qs.append(q)
        strength.append(mass / counts.clip(1))
        ess.append(np.log1p(total**2 / (w * w).sum(1).clip(1e-30)))
        ent.append(-(q * np.log(q.clip(1e-30))).sum(1))
    return (
        counts,
        np.stack(qs, 1),
        np.stack(strength, 1),
        np.stack(ess, 1),
        np.stack(ent, 1),
    )
