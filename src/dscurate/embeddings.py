"""Audio characteristic models -> one concatenated latent vector per sound.

Currently two blocks:
  * CLAP (laion/clap-htsat-unfused): 512-d semantic audio embedding, unit-normalized.
  * Audiobox Aesthetics (facebook): 4 perceptual scores (CE, CU, PC, PQ),
    rescaled from ~[1,10] to roughly unit range so they don't drown in /
    get drowned by the CLAP block.

A model that fails to load is skipped with a warning so curation still works.
"""

import logging
from pathlib import Path

import librosa
import numpy as np

log = logging.getLogger(__name__)

CLAP_MODEL = "laion/clap-htsat-unfused"
CLAP_SR = 48000
AES_KEYS = ("CE", "CU", "PC", "PQ")
AES_WEIGHT = 0.5  # contribution of the 4 aesthetics dims relative to unit-norm CLAP


class Embedder:
    """Lazily loads models on first use, then embeds files one at a time."""

    def __init__(self):
        self._clap = None
        self._aes = None
        self.model_names: list[str] = []

    def load(self, status: dict | None = None):
        status = status if status is not None else {}
        if self._clap is None:
            try:
                status["message"] = "loading CLAP model..."
                import torch
                from transformers import ClapModel, ClapProcessor

                model = ClapModel.from_pretrained(CLAP_MODEL)
                model.eval()
                processor = ClapProcessor.from_pretrained(CLAP_MODEL)
                self._clap = (model, processor, torch)
                self.model_names.append("clap")
            except Exception:
                log.exception("CLAP failed to load; continuing without it")
        if self._aes is None:
            try:
                status["message"] = "loading Audiobox Aesthetics model..."
                from audiobox_aesthetics.infer import initialize_predictor

                self._aes = initialize_predictor()
                self.model_names.append("audiobox-aesthetics")
            except Exception:
                log.exception("Audiobox Aesthetics failed to load; continuing without it")
        if self._clap is None and self._aes is None:
            raise RuntimeError("No embedding model could be loaded.")

    def embed(self, path: Path) -> np.ndarray:
        # load once (librosa/soundfile handles mp3), feed both models in memory
        audio, _ = librosa.load(path, sr=CLAP_SR, mono=True)
        parts = []
        if self._clap is not None:
            model, processor, torch = self._clap
            inputs = processor(audio=audio, sampling_rate=CLAP_SR, return_tensors="pt")
            with torch.no_grad():
                out = model.get_audio_features(**inputs)
            # transformers >=5 returns an output object; the projected,
            # L2-normalized embedding is pooler_output
            feat = (out.pooler_output if hasattr(out, "pooler_output") else out)[0].numpy()
            parts.append(feat.astype(np.float32))
        if self._aes is not None:
            import torch

            wav = torch.from_numpy(audio).unsqueeze(0)  # (1, samples)
            scores = self._aes.forward([{"path": wav, "sample_rate": CLAP_SR}])[0]
            vec = np.array([scores[k] for k in AES_KEYS], dtype=np.float32)
            parts.append((vec - 5.0) / 5.0 * AES_WEIGHT)
        return np.concatenate(parts)


def embed_missing(store, audio_dir: Path, status: dict, stop_flag):
    """Compute embeddings for every sound in the store that lacks one."""
    todo = store.sounds_without_embedding()
    status.update(total=len(todo), done=0)
    if not todo:
        status["message"] = "nothing to embed"
        return 0
    embedder = Embedder()
    embedder.load(status)
    status["message"] = f"embedding with {'+'.join(embedder.model_names)}"
    n = 0
    for item in todo:
        if stop_flag.is_set():
            status["message"] = "stopped by user"
            break
        path = audio_dir / item["filepath"]
        try:
            vec = embedder.embed(path)
        except Exception:
            log.exception("failed to embed sound %s", item["id"])
            continue
        store.set_embedding(item["id"], vec)
        n += 1
        status.update(done=n, message=f"embedded {n}/{len(todo)}")
    return n
