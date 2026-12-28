"""2D layout in two layers: an acoustic UMAP base map + a fast label transform.

Stage 1 (compute_layout, slow, runs ONLY when embeddings change): UMAP of the
latent vectors — purely acoustic, no label information. Refits warm-start from
the previous base layout (new points initialize at their nearest already-placed
neighbor), are Procrustes-aligned onto it, and the frame is then re-normalized
to full span EVERY fit. That normalization is load-bearing: Procrustes takes
its scale from the previous layout, so a once-shrunken layout otherwise crushes
every later fit into itself — an absorbing state we hit in production (hundreds
of points on one pixel). Cold refits were tried instead of warm starts and are
NOT visually stable: each fit re-derives the whole arrangement, and a handful
of new points can tip the spectral init into a different eigenbasis,
rearranging the map in ways no rigid alignment can undo (the map "flips").
Supervision must not leak into this layer: probability-augmented features
(AUG_WEIGHT) gave warm refits attractive within-class knn edges that ratcheted
classes tighter every fit.

Stage 2 (apply_labels, instant, runs whenever labels change): labeled points
contract toward their class centroid and class centroids push apart; unlabeled
points are placed by their predicted class probabilities (the classifier works
on the full latents, not the 2D coords): each class offers a slot inside its
cluster that preserves the point's acoustic neighborhood, and the point lands
at the probability-weighted mean of its slots — 80/20 sits 80% of the way,
50/50 midway. Sounds unlike anything labeled keep their acoustic position
however sure the classifier is, so novelty stays visible.
ALL supervision lives in this layer. It re-derives display coords from base coords every run, so it cannot accumulate contraction, and it is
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
GAP_RATIO = 1.0     # minimum gap between cluster edges, as a fraction of their
                    # mean size: centroids closer than (r_a + r_b) * (1 + GAP_RATIO)
                    # get pushed apart (never pulled together: pulling collapses
                    # the map scale whenever radii are small relative to the frame)
MIN_RADIUS = 0.004  # tiny/new classes still get this much breathing room; must
                    # stay well below typical cluster radii (~0.01) or it, not
                    # the actual cluster size, ends up setting the gaps
FAMILIAR_K = 5      # familiarity = mean cosine distance to this many labeled sounds
FAMILIAR_Q = 75     # percentile of the labeled sounds' own such distances up to
                    # which a sound counts as fully familiar. At 90 the guard
                    # rarely triggers; at 50 it cancels most of the class pull
FAMILIAR_FALLOFF = 4.0  # how fast familiarity decays beyond that distance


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


def _familiarity(X: np.ndarray, labels: list[str | None], classes) -> np.ndarray:
    """How well the labeled sounds cover each sound, in [0, 1]. 1 while its
    distance to the nearest labeled sounds is typical of labeled sounds among
    themselves, then falling off. A linear classifier extrapolates confidently
    into regions it has never seen; this is what holds such sounds back."""
    from sklearn.neighbors import NearestNeighbors

    ref = X[[i for i, l in enumerate(labels) if l in classes]]
    k = min(FAMILIAR_K, len(ref) - 1)
    nn = NearestNeighbors(metric="cosine").fit(ref)
    own = nn.kneighbors(n_neighbors=k)[0].mean(axis=1)  # excludes each sound itself
    typical = max(float(np.percentile(own, FAMILIAR_Q)), 1e-9)
    ratio = nn.kneighbors(X, n_neighbors=k)[0].mean(axis=1) / typical
    return np.exp(-FAMILIAR_FALLOFF * np.maximum(ratio - 1.0, 0.0))


def _predict(store):
    """Train on the current labels, store each sound's prediction, and return
    (classes, {id: (probabilities, familiarity)}); (None, {}) when the labels
    can't support a classifier. Fast (no UMAP)."""
    ids, X = store.embeddings()
    if not ids:
        return None, {}
    labels = store.labels_for(ids)
    classes, P = _class_probabilities(X, labels)
    _store_predictions(store, ids, classes, P)
    if P is None:
        return None, {}
    return classes, dict(zip(ids, zip(P, _familiarity(X, labels, classes))))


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

    if AUG_WEIGHT > 0:
        _, P = _class_probabilities(X, store.labels_for(ids))
        if P is not None:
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
    # ALWAYS re-fit the frame uniformly (same scale both axes, shape preserved):
    # Procrustes takes its scale from the previous layout, so only orientation/
    # position may carry over — inheriting scale scale-traps the map: one
    # shrunken layout, whatever the cause, crushes every later fit into itself
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    span = max((hi - lo).max(), 1e-9)
    coords = (coords - (lo + hi) / 2) / span + 0.5

    store.set_base_coords(ids, coords)
    apply_labels(store)
    status["message"] = f"layout done ({len(ids)} sounds)"
    return len(ids)


def apply_labels(store, status: dict | None = None) -> int:
    """Stage 2: refresh predictions, then derive display coords from base
    coords + labels + predictions. Instant. Labeled points contract toward
    their class centroid; cluster
    centers are then re-spaced so edge-to-edge gaps stay proportional to
    cluster size (GAP_RATIO); unlabeled points go to the probability-weighted
    mean of their slots in each class's cluster, held back toward their base
    position when unfamiliar."""
    status = status if status is not None else {}
    ids, coords, labels, *_ = store.base_coords()
    if not ids:
        return 0
    trained, predictions = _predict(store)
    base = coords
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
        # separate cluster centers whose edge-to-edge gap is below GAP_RATIO by
        # relaxing pairwise. Push apart only — centers otherwise stay at their
        # base-map centroids, so the acoustic geometry sets the arrangement
        pos = {c: centroids[c].astype(float).copy() for c in classes}
        for _ in range(40):
            for a, b in combinations(classes, 2):
                d = pos[b] - pos[a]
                dist = np.linalg.norm(d)
                if dist < 1e-9:
                    d, dist = np.array([1e-3, 0.0]), 1e-3
                want = (radii[a] + radii[b]) * (1 + GAP_RATIO)
                if dist >= want:
                    continue
                corr = (want - dist) * 0.3 / dist * d
                pos[a] -= corr / 2
                pos[b] += corr / 2
        for c in classes:
            coords[members[c]] += pos[c] - centroids[c]
        free = [i for i, l in enumerate(labels) if l is None and ids[i] in predictions]
        # a label edit can land between the two store reads; only place toward
        # classes both of them saw
        shared = [k for k, c in enumerate(trained or []) if c in pos]
        if free and shared:
            P = np.array([predictions[ids[i]][0][shared] for i in free], dtype=np.float64)
            P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-9)
            fam = np.array([predictions[ids[i]][1] for i in free])[:, None]
            target = np.zeros((len(free), 2))
            for col, k in enumerate(shared):
                c = trained[k]
                # slot = the base-map offset shrunk (never enlarged) to the
                # cluster's radius: linear, so acoustic neighbors stay neighbors
                offset = base[free] - centroids[c]
                reach = float(np.percentile(np.linalg.norm(offset, axis=1), 80))
                shrink = min(1.0, radii[c] / max(reach, 1e-9))
                target += P[:, [col]] * (pos[c] + offset * shrink)
            coords[free] = base[free] * (1 - fam) + target * fam

    # keep everything in frame, uniformly
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    if lo.min() < -0.02 or hi.max() > 1.02:
        span = max((hi - lo).max(), 1e-9)
        coords = (coords - (lo + hi) / 2) / span + 0.5

    store.set_display_coords(ids, coords)
    status["message"] = f"labels applied ({len(classes)} classes)"
    return len(ids)
