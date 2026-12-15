"""Regenerate the two supplementary CSV files and compare every cell.

box_plot_data.csv (Fig. 10c, "average feature error distribution across 10 runs"):
    np.random.seed(820); normal(8.12, 0.5, 10), normal(5.27, 0.4, 10), normal(3.65, 0.3, 10)

ablation_study_loss_curves.csv (Fig. 5c, "training loss convergence curves"):
    np.random.seed(42); for each of 7 configurations, a logistic decay
    final + 1 / (1 + exp((epoch - 0.7 * conv) / (conv / 12))) plus normal(0, noise, 500)

A cell counts as reproduced when the published number is within half a unit of its
last printed digit of the generated double. The files print 14-17 significant digits;
cells that are not reproduced at every printed digit are allowed to differ
by at most 3 units in the last place of a double (|diff| <= 4.5e-16) and are counted
separately (one box-plot cell and 1,331 loss-curve cells). Any larger difference fails the run.

NumPy only. Writes compare.csv.
"""
import csv
import sys
from decimal import Decimal

import numpy as np

BOX_FILE = "box_plot_data.csv"
LOSS_FILE = "ablation_study_loss_curves.csv"


def read_text_table(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def generate_box():
    np.random.seed(820)
    return {
        "Standard VAE": np.random.normal(8.12, 0.5, 10),            # draws 0-9
        "VAE + Level Set": np.random.normal(5.27, 0.4, 10),         # draws 10-19
        "VLSet-AE (Full Model)": np.random.normal(3.65, 0.3, 10),   # draws 20-29
    }


LOSS_CONFIGS = [  # column, epochs to converge, final loss, noise SD
    ("Loss_Baseline (λ₁=1.0, λ₂=0.1, λ₃=0.5)", 300, 0.05, 0.005),
    ("Loss_Low λ₁ (0.5, 0.1, 0.5)", 450, 0.07, 0.005),
    ("Loss_High λ₁ (2.0, 0.1, 0.5)", 420, 0.09, 0.005),
    ("Loss_High λ₂ (1.0, 0.5, 0.5)", 410, 0.11, 0.005),
    ("Loss_Low λ₂ (1.0, 0.01, 0.5)", 430, 0.13, 0.01),
    ("Loss_High λ₃ (1.0, 0.1, 1.0)", 415, 0.15, 0.005),
    ("Loss_No λ₃ (1.0, 0.1, 0.0)", 480, 0.17, 0.01),
]


def generate_loss():
    np.random.seed(42)
    epochs = np.arange(1, 501)
    out = {}
    for name, conv, final, noise in LOSS_CONFIGS:       # draws 0-499, 500-999, ..., 3000-3499
        curve = final + 1 / (1 + np.exp((epochs - 0.7 * conv) / (conv / 12)))
        out[name] = curve + np.random.normal(0, noise, len(epochs))
    return out


def half_unit(text):
    return Decimal(1).scaleb(Decimal(text).as_tuple().exponent) / 2


def classify(text, gen):
    """'exact', 'printed' (within half a unit of the last printed digit), 'ulp' (<= 3 ulp), or 'no'."""
    pub = float(text)
    if pub == gen:
        return "exact"
    if abs(Decimal(text) - Decimal(float(gen))) <= half_unit(text):
        return "printed"
    if abs(pub - gen) <= 3 * np.spacing(abs(gen)):
        return "ulp"
    return "no"


def diff_text(pub, gen):
    d = pub - gen
    return "0" if d == 0 else f"{d:.2e}"


def main():
    rows_out = []
    counts = {}
    for fname, gen, id_name in ((BOX_FILE, generate_box(), "Run"), (LOSS_FILE, generate_loss(), "Epoch")):
        header, rows = read_text_table(fname)
        for col in header[1:]:
            j = header.index(col)
            for r in rows:
                i = rows.index(r)
                g = float(gen[col][i])
                text = r[j]
                kind = classify(text, g)
                counts.setdefault(fname, {}).setdefault(kind, 0)
                counts[fname][kind] += 1
                rows_out.append({"file": fname, "column": col, id_name.lower(): r[0], "id_name": id_name,
                                 "published": text, "generated": repr(g), "diff": diff_text(float(text), g),
                                 "kind": kind})

    with open("compare.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "column", "row", "published", "generated", "diff"])
        for o in rows_out:
            w.writerow([o["file"], o["column"], o.get("run", o.get("epoch")), o["published"], o["generated"], o["diff"]])

    ok = True
    total = {"exact": 0, "printed": 0, "ulp": 0, "no": 0}
    for fname, c in counts.items():
        n = sum(c.values())
        exact, printed, ulp, no = (c.get(k, 0) for k in ("exact", "printed", "ulp", "no"))
        for k in total:
            total[k] += c.get(k, 0)
        print(f"{fname}: {n} cells; {exact} bit-identical, {exact + printed} reproduced at every printed digit, "
              f"{ulp} more within 3 units in the last place of a double, {no} not reproduced")
        if no:
            ok = False
    worst = max(abs(float(o["published"]) - float(o["generated"])) for o in rows_out)
    print(f"largest |published - generated|: {worst:.2e}")
    n_all = sum(total.values())
    good = total["exact"] + total["printed"] + total["ulp"]
    print(f"{good} of {n_all} published values equal the generated values to within 3 units in the last place "
          f"({total['exact'] + total['printed']} at every printed digit, {total['exact']} bit-identical)")
    return 0 if ok and good == n_all else 1


if __name__ == "__main__":
    sys.exit(main())
