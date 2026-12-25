"""Shared error of Qwen2.5-0.5B-Instruct on MMLU (one contract = one subject), from the saved answer scores."""
from pathlib import Path

import pandas as pd

from calibration_floor.mmlu import conf, effective, recal

d = pd.read_csv(Path(__file__).resolve().parents[1]/"data/mmlu/qwen2.5-0.5b_logits.csv")
L = d[list("ABCD")].values; y = (L.argmax(1) == d.answer).astype(float).values; s = d.subject.values
r, _ = effective(recal(conf(L), y, s), y, s)
print(f"accuracy {y.mean():.3f}, sigma {r['sig_eff']:.3f} ({r['lo']:.3f} to {r['hi']:.3f}), deposit at 1% {r['stake1']:.2f}x")
