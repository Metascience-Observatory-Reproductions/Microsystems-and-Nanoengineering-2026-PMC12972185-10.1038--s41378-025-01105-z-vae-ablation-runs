"""Print the README's "Blocks by seed" table from replay.py's block definitions and compare.csv."""
import csv

from replay import LOSS_CONFIGS

with open("compare.csv", newline="", encoding="utf-8") as fh:
    cmp_rows = list(csv.DictReader(fh))


def cells(fname, cols):
    return sum(1 for r in cmp_rows if r["file"] == fname and r["column"] in cols)


box_cols = ["Standard VAE", "VAE + Level Set", "VLSet-AE (Full Model)"]
loss_cols = [c[0] for c in LOSS_CONFIGS]
rows = [
    (820, "NumPy legacy `normal`", 3, cells("box_plot_data.csv", box_cols), "0-29",
     "`box_plot_data.csv` (Fig. 10c): 3 columns x runs 0-9"),
    (42, "NumPy legacy `normal`", 7, cells("ablation_study_loss_curves.csv", loss_cols), "0-3499",
     "`ablation_study_loss_curves.csv` (Fig. 5c): 7 columns x epochs 1-500"),
]
print("| seed | generator | blocks | cells | draws used | where |")
print("|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:,} | {r[4]} | {r[5]} |")
print(f"| **total** | | **{sum(r[2] for r in rows)}** | **{sum(r[3] for r in rows):,}** | | |")
