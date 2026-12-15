"""Consistency checks that need no random-number generator.

Recomputes the statistics the paper reports from the supplementary files, compares the
files with the paper's Tables 4 and 5, and summarises figure_comparison.csv (written by
make_overlays.py). NumPy only.
"""
import csv

import numpy as np


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def column(path, name):
    h, rows = read(path)
    return np.array([float(r[h.index(name)]) for r in rows])


n = 0


def obs(text):
    global n
    n += 1
    print(f"{n}. {text}")


VARIANTS = ["Standard VAE", "VAE + Level Set", "VLSet-AE (Full Model)"]
box = {v: column("box_plot_data.csv", v) for v in VARIANTS}
t5h, t5 = read("paper_table5.csv")
table5_err = {r[0]: float(r[1]) for r in t5}

# 1. the per-run values against Table 5
lines = []
for v in VARIANTS:
    x = box[v]
    lines.append(f"{v}: Table 5 average error {table5_err[v]:.2f}; mean of the 10 runs {x.mean():.3f}, "
                 f"SD {x.std(ddof=1):.3f}, median {np.median(x):.3f}")
obs("box_plot_data.csv (10 runs per variant) against Table 5 'Average Error (%)': the runs are centred on the "
    "Table 5 values but their means differ from them.\n   " + "\n   ".join(lines))

# 2. medians, quartiles and ranges against the text and the Fig. 10 caption
lines = []
for v in VARIANTS:
    x = box[v]
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    lines.append(f"{v}: median {med:.3f}, Q1-Q3 {q1:.3f}-{q3:.3f} (IQR {q3 - q1:.3f}), "
                 f"min-max {x.min():.3f}-{x.max():.3f}")
obs("Medians and spreads of box_plot_data.csv. Text: 'lowest median error (3.68%)', 'narrowest interquartile "
    "range (approximately 3.4-3.9%)', 'standard VAE (median ~8.1%) and VAE + Level Set (median ~5.3%)'. "
    "Fig. 10 caption: 'median error of 3.65% and narrow range (3.4-3.9%)'.\n   " + "\n   ".join(lines))
iqr = {v: np.subtract(*np.percentile(box[v], [75, 25])) for v in VARIANTS}
sd = {v: box[v].std(ddof=1) for v in VARIANTS}
obs(f"Narrowest IQR in the file: {min(iqr, key=iqr.get)} ({min(iqr.values()):.3f}); smallest SD: "
    f"{min(sd, key=sd.get)} ({min(sd.values()):.3f}). VLSet-AE: IQR {iqr['VLSet-AE (Full Model)']:.3f}, "
    f"SD {sd['VLSet-AE (Full Model)']:.3f}.")

# 4. bar_plot_data.csv = Table 5
bh, bar = read("bar_plot_data.csv")
same = all([float(a) for a in b[1:]] == [float(c) for c in t[1:]] for b, t in zip(bar, t5))
obs(f"bar_plot_data.csv (Fig. 10a) equals Table 5 in all {len(bar) * (len(bh) - 1)} numeric cells: {same}.")

# 5. ablation_study_summary.csv against Table 4
sh, summ = read("ablation_study_summary.csv")
t4h, t4 = read("paper_table4.csv")
pairs = [("Accuracy (%)", "Accuracy (%)"), ("Average Error (%)", "Avg. Error (%)"),
         ("Scallop Depth Error (%)", "Scallop Depth Error (%)"), ("Profile Angle Error (%)", "Profile Angle Error (%)")]
agree = sum(float(s[sh.index(a)]) == float(t[t4h.index(b)]) for s, t in zip(summ, t4) for a, b in pairs)
ep_file = [int(s[sh.index("Epochs to Converge")]) for s in summ]
ep_tab = [int(t[t4h.index("Training Stability (Epochs to Converge)")].split(" epochs")[0].split(", ")[-1]) for t in t4]
obs(f"ablation_study_summary.csv against Table 4: {agree} of {len(summ) * len(pairs)} accuracy/error cells agree. "
    f"'Epochs to Converge' differs: file {ep_file}, Table 4 {ep_tab} (file minus table {[a - b for a, b in zip(ep_file, ep_tab)]}).")

# 6. loss-curve noise per configuration (no generator: second differences of the file)
lh, lrows = read("ablation_study_loss_curves.csv")
L = np.array([[float(c) for c in r[1:]] for r in lrows])
lines = []
for j, name in enumerate(lh[1:]):
    d2 = np.diff(L[:100, j], 2)            # epochs 1-100: the curve is flat there
    lines.append(f"{name}: noise SD estimate {d2.std(ddof=1) / np.sqrt(6):.4f}")
obs("Noise in ablation_study_loss_curves.csv, epochs 1-100 (SD of second differences / sqrt 6). The text says "
    "'increased noise for unstable cases (Low λ2, No λ3)'.\n   " + "\n   ".join(lines))

# 7. curve midpoints against 'an inflection point at 70% of each configuration's epoch'
lines = []
for j, name in enumerate(lh[1:]):
    y = L[:, j]
    k = np.convolve(y, np.ones(21) / 21, mode="same")
    lo, hi = k[10:-10].min(), k[10:-10].max()
    mid = np.argmax(k[10:-10] < 0.5 * (lo + hi)) + 11
    lines.append(f"{name}: smoothed curve crosses half-way at epoch {mid}; 0.7 x file 'Epochs to Converge' "
                 f"= {0.7 * ep_file[j]:.1f}; 0.7 x Table 4 epochs = {0.7 * ep_tab[j]:.1f}")
obs("Half-way point of each loss curve (21-epoch running mean):\n   " + "\n   ".join(lines))

# 8. loss_curves_data.csv (Fig. 10b) endpoints against the Fig. 10 caption
fh_, frows = read("loss_curves_data.csv")
F = np.array([[float(c) for c in r[1:]] for r in frows])
lines = [f"{name}: epoch 1000 {F[-1, j]:.3f}, mean of epochs 901-1000 {F[-100:, j].mean():.3f}"
         for j, name in enumerate(fh_[1:])]
obs(f"loss_curves_data.csv (Fig. 10b, {len(frows)} epochs; global min {F.min():.3f}, max {F.max():.3f}). "
    "Caption: 'stabilizing at 0.09-0.11 over 1000 epochs, compared to 0.13-0.18 for VAE + Level Set and "
    "0.27-0.31 for standard VAE'.\n   " + "\n   ".join(lines))

# 9. figure comparison
with open("figure_comparison.csv", newline="", encoding="utf-8") as fh:
    fc = list(csv.DictReader(fh))
for fig in ("Fig. 5c", "Fig. 10c"):
    rr = [r for r in fc if r["figure"] == fig]
    obs(f"{fig} against the file (make_overlays.py): {sum(int(r['agree']) for r in rr)} of "
        f"{sum(int(r['paired']) for r in rr)} paired plotted elements agree (tolerance {rr[0]['tolerance']}); "
        f"largest difference {max(float(r['max_abs_diff']) for r in rr if r['max_abs_diff']):.1e}.")
