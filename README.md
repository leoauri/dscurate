# dscurate

Iterative audio dataset curation: pull CC0 sounds from Freesound, embed them
with audio characteristic models, and curate them on a 2D map in the browser.

## Setup

1. Get a Freesound API key at <https://freesound.org/apiv2/apply> and either
   `export FREESOUND_API_KEY=...` or put it in `~/.freesound_api_key`.
2. Run the server:

```sh
uv run dscurate            # opens http://127.0.0.1:8765
```

## Workflow

1. **Download** — searches Freesound for the query (default `horn`, any field,
   CC0 license only) and downloads HQ-MP3 previews in relevance order until the
   byte budget (default 1024 MB) of *new* audio is reached. Already-downloaded
   sounds are skipped, so running it again with a budget fetches *more* sounds.
2. **Compute embeddings** — builds one latent vector per sound:
   CLAP (`laion/clap-htsat-unfused`, 512-d, unit-normalized) concatenated with
   Audiobox Aesthetics (CE/CU/PC/PQ, rescaled). First run downloads the model
   weights from Hugging Face.
3. **Fit layout** — semi-supervised UMAP into 2D. Unlabeled sounds are placed
   by latent similarity; labeled sounds additionally pull their class together
   and push other classes apart (`target_weight=0.6`).
4. **Curate** — box-drag to select points, click a class name to assign
   (create any class you like; `yes`/`no` are pre-seeded). Click a point to
   play it. With "refit layout after labeling" on, the map re-fits after each
   assignment. `delete` on a class removes those sounds *and their files*,
   then Download again to top the dataset back up.

Data lives in `data/` (sqlite + audio files), gitignored.

## Notes

- Downloads are the HQ MP3 previews, not the original uploads — originals
  need OAuth2; previews only need the API token and are format-normalized.
- Embedding models load lazily and independently: if one fails to install or
  load, the other still works (see server log).
