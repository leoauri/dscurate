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
# cap decoded audio for embedding: CLAP crops to ~10s and aesthetics averages
# 10s windows, while an uncapped hour-long field recording OOMs the process
MAX_EMBED_SECONDS = 120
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
        audio, _ = librosa.load(path, sr=CLAP_SR, mono=True, duration=MAX_EMBED_SECONDS)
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


class EmbedWorker:
    """Daemon thread that embeds sounds as they are enqueued.

    Downloads enqueue each sound id as soon as the file lands; on startup all
    sounds without embeddings are enqueued. Models load lazily on the first
    item so server startup stays fast.
    """

    def __init__(self, store, audio_dir: Path, on_embedded=None):
        import queue
        import threading

        self.store = store
        self.audio_dir = audio_dir
        self.on_embedded = on_embedded
        self.queue = queue.Queue()
        self.status = {"pending": 0, "running": False, "embedded": 0, "failed": 0,
                       "message": "idle"}
        self._embedder = Embedder()
        threading.Thread(target=self._run, daemon=True).start()

    def enqueue(self, sound_id: int):
        self.queue.put(sound_id)
        self.status["pending"] = self.queue.qsize()

    def enqueue_missing(self) -> int:
        todo = self.store.sounds_without_embedding()
        for item in todo:
            self.enqueue(item["id"])
        return len(todo)

    def _run(self):
        while True:
            sound_id = self.queue.get()
            self.status["pending"] = self.queue.qsize()
            fp = self.store.filepath(sound_id)
            if fp is None:  # deleted while queued
                continue
            path = self.audio_dir / fp
            if not path.exists():
                continue
            self.status["running"] = True  # the in-flight item isn't in qsize()
            try:
                if not self._embedder.model_names:
                    self._embedder.load(self.status)
                self.status["message"] = f"embedding {path.name}"
                vec = self._embedder.embed(path)
                self.store.set_embedding(sound_id, vec)
                self.status["embedded"] += 1
                if self.on_embedded is not None:
                    self.on_embedded()
            except Exception:
                log.exception("failed to embed sound %s", sound_id)
                self.status["failed"] += 1
            finally:
                self.status["running"] = False
            self.status["pending"] = self.queue.qsize()
            if self.queue.empty():
                self.status["message"] = "idle"
