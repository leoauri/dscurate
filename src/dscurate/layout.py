"""2D layout in two stages: a stable UMAP base map + a fast label transform.

Stage 1 (compute_layout, slow, runs when embeddings change): unsupervised UMAP
of the latent vectors. Kept visually stable across refits by warm-starting
from the previous base layout (new points initialize at their nearest
already-placed neighbor) and Procrustes-aligning the result onto the previous
layout — a UMAP embedding is only defined up to rotation/scale anyway.

Stage 2 (apply_labels, instant, runs whenever labels change): labeled points
contract toward their class centroid and class centroids push apart, so same
classes move together and different classes move further apart — without
re-running UMAP, so nothing else on the map moves at all.

We deliberately do NOT feed labels to UMAP itself: its categorical target can
only reweight existing neighbor-graph edges, which measurably fails to pull
together same-class sounds that aren't already neighbors, while making every
refit rearrange the whole map.
"""

import logging

import numpy as np

log = logging.getLogger(__name__)

INIT_SCALE = 10.0   # stored coords are ~[0,1]; UMAP layouts naturally span ~10s
CONTRACT = 0.45     # how far labeled points move toward their class centroid
SEPARATE = 0.08     # how far each class centroid is pushed away from the others


def _procrustes(A: np.ndarray, B: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Similarity transform (rotation/reflection + scale + translation) that
    best maps A onto B, applied to pts."""
    muA, muB = A.mean(axis=0), B.mean(axis=0)
    A0, B0 = A - muA, B - muB
    U, S, Vt = np.linalg.svd(A0.T @ B0)
    R = U @ Vt
    s = S.sum() / max((A0**2).sum(), 1e-12)
    return (pts - muA) * s @ R + muB


def compute_layout(store, status: dict | None = None) -> int:
    """Stage 1: (re)fit the base UMAP map. Ends by re-applying labels."""
    status = status if status is not None else {}
    ids, X = store.embeddings()
    if len(ids) < 5:
        status["message"] = f"need at least 5 embedded sounds, have {len(ids)}"
        return 0

    prev_ids, prev_coords, _ = store.base_coords()
    prev = {sid: prev_coords[i] for i, sid in enumerate(prev_ids)}
    shared = [i for i, sid in enumerate(ids) if sid in prev]

    init = "spectral"
    if len(shared) >= 3:
        from sklearn.neighbors import NearestNeighbors

        prev_pts = np.array([prev[ids[i]] for i in shared])
        init_arr = np.empty((len(ids), 2))
        new_idx = [i for i in range(len(ids)) if ids[i] not in prev]
        init_arr[shared] = prev_pts
        if new_idx:
            nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(X[shared])
            nearest = nn.kneighbors(X[new_idx], return_distance=False)[:, 0]
            rng = np.random.default_rng(0)
            init_arr[new_idx] = prev_pts[nearest] + rng.normal(0, 0.01, (len(new_idx), 2))
        init = init_arr * INIT_SCALE

    import umap  # deferred: slow import

    n_neighbors = min(15, len(ids) - 1)
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric="cosine",
        init=init,
        n_epochs=150 if isinstance(init, np.ndarray) else None,
        random_state=42,
    )
    status["message"] = f"fitting UMAP on {len(ids)} sounds"
    coords = reducer.fit_transform(X)

    mins, maxs = coords.min(axis=0), coords.max(axis=0)
    coords = (coords - mins) / np.maximum(maxs - mins, 1e-9)

    if len(shared) >= 3:
        coords = _procrustes(coords[shared], np.array([prev[ids[i]] for i in shared]), coords)
        lo, hi = coords.min(axis=0), coords.max(axis=0)
        if lo.min() < -0.1 or hi.max() > 1.1:
            # re-fit the frame uniformly (same scale both axes) to preserve shape
            span = max((hi - lo).max(), 1e-9)
            coords = (coords - (lo + hi) / 2) / span + 0.5

    store.set_base_coords(ids, coords)
    apply_labels(store)
    status["message"] = f"layout done ({len(ids)} sounds)"
    return len(ids)


def apply_labels(store, status: dict | None = None) -> int:
    """Stage 2: derive display coords from base coords + labels. Instant."""
    status = status if status is not None else {}
    ids, coords, labels = store.base_coords()
    if not ids:
        return 0
    coords = coords.copy()

    classes = sorted({l for l in labels if l is not None})
    if classes:
        members = {c: [i for i, l in enumerate(labels) if l == c] for c in classes}
        centroids = {c: coords[m].mean(axis=0) for c, m in members.items()}
        for c in classes:
            g = centroids[c]
            # push away from the other classes' centroids
            if len(classes) > 1:
                others = np.mean([centroids[o] for o in classes if o != c], axis=0)
                d = g - others
                n = np.linalg.norm(d)
                shift = d / n * SEPARATE if n > 1e-9 else np.zeros(2)
            else:
                shift = np.zeros(2)
            m = members[c]
            coords[m] = coords[m] * (1 - CONTRACT) + g * CONTRACT + shift

    # keep everything in frame, uniformly
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    if lo.min() < -0.02 or hi.max() > 1.02:
        span = max((hi - lo).max(), 1e-9)
        coords = (coords - (lo + hi) / 2) / span + 0.5

    store.set_display_coords(ids, coords)
    status["message"] = f"labels applied ({len(classes)} classes)"
    return len(ids)
