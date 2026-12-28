# dscurate

Iterative audio dataset curation: pull CC0 sounds from Freesound, embed them
with audio characteristic models, and curate them on a 2D map in the browser.

## Setup

1. Create an API credential at <https://freesound.org/apiv2/apply>:
   - put the **client secret / api key** in `~/.freesound_api_key`
     (or `FREESOUND_API_KEY`),
   - put the **client id** in `~/.freesound_client_id`
     (or `FREESOUND_CLIENT_ID`),
   - optionally set the credential's redirect URI to
     `http://localhost:8765/oauth/callback` — then the "Connect Freesound"
     link flows straight back into the app. Without it, Freesound shows you
     an authorization code to paste into the sidebar instead.
2. Run the server:

```sh
uv run dscurate            # opens http://127.0.0.1:8765
```

3. Click **Connect Freesound account** once; the OAuth token is cached in
   `~/.freesound_oauth.json` and refreshed automatically.

## Workflow

1. **Download** — searches Freesound for the query (default `horn`, any field,
   CC0 license only) and downloads **original files** via OAuth2 in relevance
   order until the **total dataset size** reaches the limit (default 1024 MB).
   Sounds already present are skipped; oversized files that don't fit the
   remaining budget are passed over in favor of smaller ones.
2. **Embedding & layout run automatically.** Each file is embedded the moment
   it lands (CLAP `laion/clap-htsat-fused` 512-d + Audiobox Aesthetics
   CE/CU/PC/PQ + 13 librosa acoustic descriptors; each block is unit-normalized
   per sound and weighted, making the weights interpretable mixing fractions
   of the cosine metric). The 2D map has two layers. A UMAP **base layout** —
   purely acoustic, no label information — refits when embeddings change
   (warm-started from the previous layout and Procrustes-aligned to it, so
   refits drift rather than jump). On top of it, an **instant label
   transform** runs whenever labels change: labeled sounds contract toward
   their class centroid and class centroids push apart, and *unlabeled*
   sounds are placed by their predicted class probabilities — a logistic
   regression trained on your labels over the full latents. An 80/20 sound
   sits 80% of the way toward the likelier cluster, a 50/50 one midway, and
   acoustic neighbors stay together inside a cluster. Sounds unlike anything
   you have labeled keep their acoustic position. The effect needs ≥2 classes with ≥2
   examples each, and strengthens with more (and more balanced) labels. First
   embed run downloads model weights from Hugging Face.
3. **Curate** — lasso-drag to select points, click a class name to assign
   (create any class you like; `yes`/`no` are pre-seeded). Click a point to
   play it; ■ or Esc stops playback. `delete` on a class removes those sounds
   *and their files* — then Download again to top the dataset back up to the
   size limit.

Data lives in `data/` (sqlite + audio files), gitignored.

## Notes

- Original files come in whatever format was uploaded (wav/aiff/flac/mp3/ogg…).
  Formats the browser can't play natively (and large or high-bit-depth files)
  are transcoded on first play into a cached low-bitrate mono mp3 for fast
  in-browser auditioning; embedding decodes the originals via libsndfile.
- Embedding models load lazily and independently: if one fails to load, the
  other still works (see server log).

## License & citation

MIT-licensed (see `LICENSE`). If you use dscurate in your research, please
cite it — see `CITATION.cff`.
