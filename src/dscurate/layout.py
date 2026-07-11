"""2D layout of the latent vectors with (semi-supervised) UMAP.

When sounds have user-assigned classes, they are passed to UMAP as categorical
targets (-1 = unlabeled), which pulls same-class sounds together and pushes
different classes apart while unlabeled sounds are placed by latent similarity.
"""

import logging

import numpy as np

log = logging.getLogger(__name__)

TARGET_WEIGHT = 0.6  # 0 = ignore labels, 1 = labels dominate


def compute_layout(store, status: dict | None = None) -> int:
    status = status if status is not None else {}
    ids, X = store.embeddings()
    if len(ids) < 5:
        status["message"] = f"need at least 5 embedded sounds, have {len(ids)}"
        return 0

    labels = store.labels_for(ids)
    classes = sorted({l for l in labels if l is not None})
    y = np.array([classes.index(l) if l is not None else -1 for l in labels])

    import umap  # deferred: slow import

    n_neighbors = min(15, len(ids) - 1)
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric="cosine",
        target_metric="categorical",
        target_weight=TARGET_WEIGHT,
    )
    status["message"] = f"fitting UMAP on {len(ids)} sounds ({len(classes)} classes)"
    if classes:
        coords = reducer.fit_transform(X, y=y)
    else:
        coords = reducer.fit_transform(X)

    # normalize to [0,1] for the frontend
    mins, maxs = coords.min(axis=0), coords.max(axis=0)
    span = np.maximum(maxs - mins, 1e-9)
    coords = (coords - mins) / span

    store.set_coords(ids, coords)
    status["message"] = f"layout done ({len(ids)} sounds)"
    return len(ids)
