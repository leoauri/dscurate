"""Audio characteristic models -> one concatenated latent vector per sound.

Three blocks:
  * CLAP (laion/clap-htsat-fused): 512-d semantic audio embedding. The fused
    checkpoint does feature fusion over long audio (3 crops + a downsampled
    global view), so files beyond 10s are represented whole — the unfused
    model silently truncated to the first ~10s.
  * Audiobox Aesthetics (facebook): 4 perceptual scores (CE, CU, PC, PQ).
  * Acoustic descriptors (librosa): 13 signal-level stats — duration, level,
    dynamics, brightness, noisiness, pitch, onset rate, ... — covering the
    physical properties CLAP's semantic space underrepresents.

Each block is L2-normalized per sound, then scaled by BLOCK_WEIGHTS. With
unit-norm blocks the cosine similarity of two concatenated vectors is exactly
the w²-weighted mean of the per-block cosines, so the weights are directly
interpretable mixing fractions, independent of block dimension or raw scale
(the previous hand-tuned AES_WEIGHT guessed at this). Normalization is
per-sound only — no dataset statistics — so stored vectors stay valid as the
dataset grows. The aes and desc blocks get a constant 1.0 appended before
normalizing so block magnitude (overall quality / overall extremeness)
survives as direction — scalar multiples of a pattern stay distinguishable.
CLAP needs no constant: the model emits unit-norm vectors, so there is no
magnitude to preserve.

A model that fails to load is skipped with a warning so curation still works.
"""

import logging
from pathlib import Path

import librosa
import numpy as np

log = logging.getLogger(__name__)

CLAP_MODEL = "laion/clap-htsat-fused"
CLAP_SR = 48000
# cap decoded audio for embedding: fused CLAP samples 3 crops + a global view
# and aesthetics averages 10s windows, while an uncapped hour-long field
# recording OOMs the process
MAX_EMBED_SECONDS = 120
AES_KEYS = ("CE", "CU", "PC", "PQ")
# relative influence of each unit-norm block on the concatenated cosine
# (proportional to weight²): descriptors on par with CLAP because the
# curation-relevant gaps are acoustic, aesthetics as a supporting signal
BLOCK_WEIGHTS = {"clap": 1.0, "aes": 0.5, "desc": 1.0}

# active frames = within this many dB of the file's peak; spectral stats are
# computed on these so leading/trailing silence doesn't skew them
ACTIVE_DB = 40.0


def _descriptors(audio: np.ndarray, sr: int) -> np.ndarray:
    """13 acoustic descriptors, each squashed by fixed constants (no dataset
    stats) to roughly [-1, 1]. Centers/scales are hand-set to typical
    Freesound material; tanh bounds the outliers."""
    eps = 1e-9
    n_fft, hop = 2048, 1024
    dur = max(len(audio) / sr, eps)
    S = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop))
    rms_db = librosa.amplitude_to_db(librosa.feature.rms(S=S)[0] + eps, ref=1.0)
    cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    bw = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]
    flat_db = np.log10(librosa.feature.spectral_flatness(S=S)[0] + 1e-6)
    roll = librosa.feature.spectral_rolloff(S=S, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(audio, frame_length=n_fft, hop_length=hop)[0]
    n = min(len(rms_db), len(zcr))  # zcr framing can differ by one frame
    rms_db, cent, bw, flat_db, roll, zcr = (
        a[:n] for a in (rms_db, cent, bw, flat_db, roll, zcr))
    mask = rms_db > rms_db.max() - ACTIVE_DB
    if not mask.any():
        mask[:] = True

    onsets = librosa.onset.onset_detect(y=audio, sr=sr, hop_length=hop)
    # pitch via yin (pyin's viterbi is ~70x slower and was unstable here);
    # voicing = frames whose f0 track is locally stable — pitched material
    # holds a pitch, noise jitters (horns ~0.95, field recordings ~0.3)
    f0 = librosa.yin(audio, fmin=50, fmax=2000, sr=sr,
                     frame_length=n_fft, hop_length=hop)[:n]
    lf = np.log2(f0)
    voiced = mask & (np.abs(np.diff(lf, prepend=lf[:1])) < 0.1)
    pitch = np.log2(np.median(f0[voiced]) / 440.0) / 2.0 if voiced.any() else 0.0

    feats = np.tanh([
        np.log10(dur / 10.0),                                   # duration
        (rms_db[mask].mean() + 25.0) / 15.0,                    # level (dBFS)
        rms_db[mask].std() / 10.0,                              # dynamics
        2 * mask.mean() - 1,                                    # active fraction
        np.log2(max(cent[mask].mean(), 20.0) / 1500.0) / 2.0,   # brightness
        np.log2(np.clip(cent[mask], 20.0, None)).std(),         # brightness variability
        np.log2(max(bw[mask].mean(), 20.0) / 1500.0) / 2.0,     # bandwidth
        (flat_db[mask].mean() + 3.0) / 2.0,                     # noisiness (flatness)
        np.log2(max(roll[mask].mean(), 20.0) / 3000.0) / 2.0,   # rolloff
        zcr[mask].mean() * 10.0,                                # zero-crossing rate
        np.log1p(len(onsets) / dur) / 1.5,                      # onset rate
        pitch,                                                  # median f0 (octaves re 440)
        2 * voiced.sum() / max(mask.sum(), 1) - 1,              # voicedness
    ])
    return np.nan_to_num(feats).astype(np.float32)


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
        if "descriptors" not in self.model_names:
            self.model_names.append("descriptors")
        if self._clap is None and self._aes is None:
            log.warning("no neural embedding model loaded; descriptors only")

    def embed(self, path: Path) -> np.ndarray:
        # load once (librosa/soundfile handles mp3), feed all blocks in memory
        audio, _ = librosa.load(path, sr=CLAP_SR, mono=True, duration=MAX_EMBED_SECONDS)
        blocks: list[tuple[str, np.ndarray]] = []
        if self._clap is not None:
            model, processor, torch = self._clap
            inputs = processor(audio=audio, sampling_rate=CLAP_SR, return_tensors="pt")
            with torch.no_grad():
                out = model.get_audio_features(**inputs)
            # transformers >=5 returns an output object; the projected,
            # L2-normalized embedding is pooler_output
            feat = (out.pooler_output if hasattr(out, "pooler_output") else out)[0].numpy()
            blocks.append(("clap", feat))
        if self._aes is not None:
            import torch

            wav = torch.from_numpy(audio).unsqueeze(0)  # (1, samples)
            scores = self._aes.forward([{"path": wav, "sample_rate": CLAP_SR}])[0]
            vec = (np.array([scores[k] for k in AES_KEYS]) - 5.0) / 5.0
            blocks.append(("aes", np.append(vec, 1.0)))
        blocks.append(("desc", np.append(_descriptors(audio, CLAP_SR), 1.0)))
        parts = []
        for name, vec in blocks:
            vec = np.nan_to_num(np.asarray(vec, dtype=np.float32))
            norm = float(np.linalg.norm(vec))
            parts.append(BLOCK_WEIGHTS[name] * (vec / norm if norm > 1e-6 else vec))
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
