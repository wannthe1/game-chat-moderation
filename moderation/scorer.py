"""Run the exported model on a CPU. Needs only onnxruntime, tokenizers and numpy."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from . import ROOT, calibration
from .decode import decode
from .text import clean

LABELS = ("toxic", "scam")
MAX_LEN = 512  # longer than in training, so an insult cannot hide behind padding text
SERVING = ROOT / "models/serving"


class Scorer:
    def __init__(self, folder: Path = SERVING, model: str = "full.onnx", threads: int = 2):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(folder / model), options, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_LEN)
        self.tokenizer.enable_padding()
        self.calibration = json.loads((folder / "calibration.json").read_text())

    def raw(self, texts: list[str]) -> np.ndarray:
        """Uncalibrated scores for already cleaned text."""
        enc = self.tokenizer.encode_batch([decode(t) for t in texts])
        logits = self.session.run(None, {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)})[0]
        return 1 / (1 + np.exp(-logits.astype(np.float64)))

    def score(self, texts: list[str]) -> np.ndarray:
        """Calibrated scores for raw messages, one row per message, columns as in LABELS."""
        raw = self.raw([clean(t) for t in texts])
        return np.column_stack([calibration.apply(raw[:, i], self.calibration[l]) for i, l in enumerate(LABELS)])
