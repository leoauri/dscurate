"""2D layout in two layers: an acoustic UMAP base map + a fast label transform.

Stage 1 (compute_layout, slow, runs ONLY when embeddings change): UMAP of the
latent vectors — purely acoustic, no label information. Supervision must not
leak into this layer: augmenting the features with class probabilities made
every warm-started refit contract the classes a little further (attractive
within-class knn edges + warm start + Procrustes preserving only the global
frame), ratcheting the map toward one point per class over tens of fits.
Refits stay visually stable by warm-starting from the previous base layout
(new points initialize at their nearest already-placed neighbor) and
Procrustes-aligning the result onto the previous layout — a UMAP embedding is
only defined up to rotation/scale anyway.

Stage 2 (apply_labels, instant, runs whenever labels change): labeled points
contract toward their class centroid and class centroids push apart; unlabeled
points are pulled toward their *predicted* class centroid, scaled by the
classifier's confidence (the classifier works on the full latents, not the 2D
coords). ALL supervision lives in this layer. It re-derives display coords
from base coords every run, so it cannot accumulate contraction, and it is
deterministic and instant — label edits never touch the base map.

We deliberately do NOT use UMAP's own target supervision: its categorical
target can only reweight existing neighbor-graph edges, which measurably fails
to pull together same-class sounds that aren't already neighbors.
"""

import logging

import numpy as np

log = logging.getLogger(__name__)

INIT_SCALE = 10.0   # stored coords are ~[0,1]; UMAP layouts naturally span ~10s
AUG_WEIGHT = 0.0    # probability-augmentation of the base map is DISABLED: any
                    # positive weight lets warm-started refits ratchet classes
                    # tighter every fit (4x spread loss over ~60 fits at 1.0;
                    # instant total collapse above ~1.25). Class separation is
                    # stage 2's job.
CONTRACT = 0.35     # how far labeled points move toward their class centroid
GAP_RATIO = 1.0     # gap between cluster edges, as a fraction of their mean size:
                    # desired centroid distance = (r_a + r_b) * (1 + GAP_RATIO)
MIN_RADIUS = 0.004  # tiny/new classes still get this much breathing room; must
                    # stay well below typical cluster radii (~0.01) or it, not
                    # the actual cluster size, ends up setting the gaps
PRED_PULL = 1.0    # max pull of unlabeled points toward their predicted class


def _class_probabilities(X: np.ndarray, labels: list[str | None]):
    """Predicted class probabilities for every sound, when the labels can
    support a classifier: at least two classes with at least two examples
    each. Returns (classes, P) or (None, None)."""
    counts: dict[str, int] = {}
    for l in labels:
        if l is not None:
            counts[l] = counts.get(l, 0) + 1
    classes = sorted(c for c, n in counts.items() if n >= 2)
    if len(classes) < 2:
        return None, None
    idx = [i for i, l in enumerate(labels) if l in classes]
    y = [classes.index(labels[i]) for i in idx]
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(max_iter=1000, C=10).fit(X[idx], y)
    return classes, clf.predict_proba(X).astype(np.float32)


def _store_predictions(store, ids: list[int], classes, P) -> None:
    """Persist per-sound predicted class + confidence. Confidence is the top
    probability rescaled so chance level (1/k) maps to 0 and certainty to 1."""
    if P is None:
        store.set_predictions(ids, [(None, None)] * len(ids))
        return
    k = P.shape[1]
    best = P.argmax(axis=1)
    conf = (P.max(axis=1) - 1.0 / k) / (1.0 - 1.0 / k)
    store.set_predictions(ids, [(classes[b], float(c)) for b, c in zip(best, conf)])


def update_predictions(store, status: dict | None = None) -> None:
    """Refresh stored predictions from the current labels. Fast (no UMAP)."""
    ids, X = store.embeddings()
    if not ids:
        return
    classes, P = _class_probabilities(X, store.labels_for(ids))
    _store_predictions(store, ids, classes, P)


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

    cls, P = _class_probabilities(X, store.labels_for(ids))
    _store_predictions(store, ids, cls, P)
    if P is not None and AUG_WEIGHT > 0:
        X = np.hstack([X, AUG_WEIGHT * P])

    prev_ids, prev_coords, *_ = store.base_coords()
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
    """Stage 2: derive display coords from base coords + labels/predictions.
    Instant. Labeled points contract toward their class centroid; cluster
    centers are then re-spaced so edge-to-edge gaps stay proportional to
    cluster size (GAP_RATIO); unlabeled points move toward their *predicted*
    class, scaled by prediction confidence — confident predictions join the
    cluster, uncertain sounds stay between clusters."""
    status = status if status is not None else {}
    ids, coords, labels, pred_labels, pred_confs = store.base_coords()
    if not ids:
        return 0
    coords = coords.copy()

    classes = sorted({l for l in labels if l is not None})
    if classes:
        from itertools import combinations

        members = {c: [i for i, l in enumerate(labels) if l == c] for c in classes}
        centroids = {c: coords[m].mean(axis=0) for c, m in members.items()}
        for c in classes:
            m = members[c]
            coords[m] = coords[m] * (1 - CONTRACT) + centroids[c] * CONTRACT
        radii = {
            c: max(
                float(np.percentile(
                    np.linalg.norm(coords[members[c]] - centroids[c], axis=1), 80)),
                MIN_RADIUS,
            )
            for c in classes
        }
        # place cluster centers so edge-to-edge gaps match GAP_RATIO: relax
        # pairwise toward the desired distance (also pulls far clusters closer)
        pos = {c: centroids[c].astype(float).copy() for c in classes}
        for _ in range(40):
            for a, b in combinations(classes, 2):
                d = pos[b] - pos[a]
                dist = np.linalg.norm(d)
                if dist < 1e-9:
                    d, dist = np.array([1e-3, 0.0]), 1e-3
                want = (radii[a] + radii[b]) * (1 + GAP_RATIO)
                corr = (want - dist) * 0.3 / dist * d
                pos[a] -= corr / 2
                pos[b] += corr / 2
        for c in classes:
            coords[members[c]] += pos[c] - centroids[c]
        for i, l in enumerate(labels):
            if l is None and pred_labels[i] in pos and pred_confs[i]:
                # conf² keeps uncertain sounds between clusters while confident
                # ones travel most of the way; PRED_PULL > CONTRACT because
                # unlabeled points start far from the cluster, labeled inside it
                w = PRED_PULL * pred_confs[i] ** 2
                coords[i] = coords[i] * (1 - w) + pos[pred_labels[i]] * w

    # keep everything in frame, uniformly
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    if lo.min() < -0.02 or hi.max() > 1.02:
        span = max((hi - lo).max(), 1e-9)
        coords = (coords - (lo + hi) / 2) / span + 0.5

    store.set_display_coords(ids, coords)
    status["message"] = f"labels applied ({len(classes)} classes)"
    return len(ids)
