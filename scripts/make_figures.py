"""Draw figures/main_results.png from results/main_results.csv. New runs appear by themselves."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT/"results/main_results.csv"); d = d[d.group != "all articles"]
d = d.assign(main=d.group == "main test").sort_values(["main", "dataset", "model"], ascending=[True, False, False]).reset_index(drop=True)
names = [f"{m.rsplit('_', 1)[0]}, {dict(squad='SQuAD', coqa='CoQA')[s]}\n{n} contracts{'' if t else ', exploratory'}" for m, s, n, t in zip(d.model, d.dataset, d.contracts, d.main)]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left"})
fig, ax = plt.subplots(1, 2, figsize=(7.6, 1.3 + .55*len(d)), sharey=True, layout="constrained")
for a, v, k, ref, note, title, label in ((ax[0], "sigma", 1, .027, "0.027: matters at 1%\nwrongful punishment", "Shared error", "Error shared by a whole contract, σ"),
                                         (ax[1], "saving", 100, 0, "no saving", "Saving for honest agents", "Per-claim cost minus our cost (points)")):
    a.axvline(ref, color="#6B6B6B", lw=1, ls="--", zorder=0)
    a.annotate(note, (ref, len(d) - .45), xytext=(4, 0), textcoords="offset points", fontsize=8, color="#6B6B6B", va="center")
    for i, r in d.iterrows():
        a.plot([k*r[v + "_low"], k*r[v + "_high"]], [i, i], color="#1F5A92", lw=2, solid_capstyle="butt")
        a.plot(k*r[v], i, "o", ms=7, mec="#1F5A92", mew=1.6, mfc="#1F5A92" if r.main else "white")
    a.set_title(title, pad=8); a.set_xlabel(label); a.set_ylim(-.6, len(d) - .1); a.margins(x=.06)
ax[0].set_xlim(left=0); ax[0].set_yticks(range(len(d)), names); ax[0].tick_params(axis="y", length=0); ax[1].tick_params(axis="y", length=0)
fig.savefig(ROOT/"figures/main_results.png", dpi=200); print("saved")
