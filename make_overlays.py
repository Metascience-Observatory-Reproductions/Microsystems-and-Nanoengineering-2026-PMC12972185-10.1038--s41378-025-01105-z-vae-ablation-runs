"""Compare Fig. 5c and Fig. 10c of the article PDF with the two supplementary CSV files.

Reads sources/10.1038--s41378-025-01105-z.pdf (the article PDF from the PMC Open Access
bucket; not committed), box_plot_data.csv, ablation_study_loss_curves.csv and compare.csv.

* Fig. 5c is a vector line plot. Each curve's vertices are read from the PDF and converted
  to data units with the panel's own tick marks and tick labels. Every vertex is paired
  with the file's value at the same epoch.
* Fig. 10c is a vector box plot (no tick marks; labelled grid lines). Box edges, median
  lines, whisker caps and outlier circles are read from the PDF and compared with the
  quartiles, medians, whiskers (1.5 x IQR rule) and outliers recomputed from the file.

Writes figure_comparison.csv. The article is licensed CC BY-NC-ND 4.0, so the overlay
images (published panel, and the same panel with the file's values drawn on top) are
written to sources/overlays/ and are not committed.

No rngdetect import. Needs pymupdf, numpy, matplotlib.
"""
import csv
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pymupdf  # noqa: E402

PDF = "sources/10.1038--s41378-025-01105-z.pdf"
OUT_DIR = "sources/overlays"
ZOOM = 6.0                    # pixels per PDF point
LOSS_TOL = 0.001              # loss units, Fig. 5c (one PDF point is about 0.018 loss units)
BOX_TOL = 0.01                # error-% units, Fig. 10c (one PDF point is about 0.055 %)

FIG5_PAGE, FIG5_PANEL = 11, pymupdf.Rect(370, 95, 535, 195)       # page 12, panel c
FIG10_PAGE, FIG10_PANEL = 20, pymupdf.Rect(410, 110, 535, 262)


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def inside(panel, r):
    """True when rectangle r (which may have zero width or height) lies within panel."""
    return panel.x0 <= r.x0 and r.x1 <= panel.x1 and panel.y0 <= r.y0 and r.y1 <= panel.y1


def axis_fit(pairs):
    """Linear map PDF coordinate -> data value from (coordinate, label value) tick pairs."""
    c = np.array([p[0] for p in pairs])
    v = np.array([p[1] for p in pairs])
    slope, icept = np.polyfit(c, v, 1)
    resid = np.abs(slope * c + icept - v).max()
    return slope, icept, resid


# ---------------------------------------------------------------- Fig. 5c
def fig5_calibration(page):
    words = [w for w in page.get_text("words") if FIG5_PANEL.contains(pymupdf.Rect(w[:4]))]
    xlab = [(0.5 * (w[0] + w[2]), num(w[4])) for w in words if num(w[4]) is not None and w[1] > 175]
    ylab = [(0.5 * (w[1] + w[3]), num(w[4])) for w in words if num(w[4]) is not None and w[2] < 385]
    xt, yt = [], []
    for g in page.get_drawings():
        r = g["rect"]
        black = (0.0, 0.0, 0.0) in (g.get("color"), g.get("fill"))
        if not inside(FIG5_PANEL, r) or not black or any(it[0] != "l" for it in g["items"]):
            continue
        if r.width < 0.01 and 1.0 < r.height < 1.5:      # x tick: short vertical line below the axis
            xt.append(r.x0)
        if r.height < 0.01 and 1.0 < r.width < 1.5:      # y tick: short horizontal line left of the axis
            yt.append(r.y0)
    xpairs = [(x, min(xlab, key=lambda l: abs(l[0] - x))[1]) for x in xt]
    ypairs = [(y, min(ylab, key=lambda l: abs(l[0] - y))[1]) for y in yt]
    return axis_fit(xpairs), axis_fit(ypairs), xpairs, ypairs


def fig5_curves(page):
    curves, legend = [], []
    for g in page.get_drawings():
        r = g["rect"]
        if not inside(FIG5_PANEL, r) or not g.get("color") or abs((g.get("width") or 0) - 0.72) > 0.01:
            continue
        if len(g["items"]) > 100:
            pts = [g["items"][0][1]] + [it[2] for it in g["items"]]
            curves.append((tuple(g["color"]), pts))
        elif len(g["items"]) == 1 and r.width > 5:
            legend.append((r.y0, tuple(g["color"])))
    order = [c for _, c in sorted(legend)]          # legend order, top to bottom
    return {c: pts for c, pts in curves}, order


def compare_fig5(rows_out):
    doc = pymupdf.open(PDF)
    page = doc[FIG5_PAGE]
    (sx, ix, rx), (sy, iy, ry), xpairs, ypairs = fig5_calibration(page)
    header, rows = read_csv("ablation_study_loss_curves.csv")
    data = {c: np.array([float(r[header.index(c)]) for r in rows]) for c in header[1:]}
    epochs = np.array([int(r[0]) for r in rows])
    curves, order = fig5_curves(page)
    plotted = []
    for col, colour in zip(header[1:], order):
        pts = curves[colour]
        ep = np.array([sx * p.x + ix for p in pts])
        val = np.array([sy * p.y + iy for p in pts])
        k = np.rint(ep).astype(int)
        on_epoch = np.abs(ep - k) < 0.05
        inside = on_epoch & (k >= 1) & (k <= 500)
        diffs = np.full(len(pts), np.nan)
        diffs[inside] = val[inside] - data[col][k[inside] - 1]
        agree = int(np.sum(np.abs(diffs[inside]) <= LOSS_TOL))
        rows_out.append({
            "figure": "Fig. 5c", "element": col, "file": "ablation_study_loss_curves.csv",
            "plotted": len(pts), "file_values": len(data[col]), "paired": int(inside.sum()),
            "agree": agree, "tolerance": f"±{LOSS_TOL} loss", "max_abs_diff": f"{np.nanmax(np.abs(diffs)):.1e}",
            "note": f"{len(set(k[inside]))} distinct epochs plotted; {int((~on_epoch).sum())} vertices between epochs",
        })
        plotted.append((col, ep, val))
    print(f"Fig. 5c calibration: x ticks {[(round(a, 2), b) for a, b in xpairs]} (max resid {rx:.2e}); "
          f"y ticks {[(round(a, 2), b) for a, b in ypairs]} (max resid {ry:.2e})")
    return page, (sx, ix, sy, iy), epochs, data, header[1:]


# ---------------------------------------------------------------- Fig. 10c
def box_stats(v):
    v = np.sort(v)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    lo = v[v >= q1 - 1.5 * iqr].min()
    hi = v[v <= q3 + 1.5 * iqr].max()
    out = v[(v < lo) | (v > hi)]
    return {"q1": q1, "median": med, "q3": q3, "whisker_lo": lo, "whisker_hi": hi, "outliers": list(out)}


def compare_fig10(rows_out):
    doc = pymupdf.open(PDF)
    page = doc[FIG10_PAGE]
    words = [w for w in page.get_text("words") if FIG10_PANEL.contains(pymupdf.Rect(w[:4]))]
    ylab = [(0.5 * (w[1] + w[3]), num(w[4])) for w in words if num(w[4]) is not None and w[2] < 433]
    grid = []
    for g in page.get_drawings():
        r = g["rect"]
        f = g.get("fill")
        if inside(FIG10_PANEL, r) and f and abs(f[0] - 0.8588) < 0.001 and r.width > 90 and r.height < 0.5:
            grid.append(0.5 * (r.y0 + r.y1))
    pairs = [(y, min(ylab, key=lambda l: abs(l[0] - y))[1]) for y in grid]
    sy, iy, ry = axis_fit(pairs)
    to_val = lambda y: sy * y + iy  # noqa: E731
    print(f"Fig. 10c calibration: grid lines {[(round(a, 2), b) for a, b in sorted(pairs)]} (max resid {ry:.2e})")

    boxes, hlines, circles = [], [], []
    for g in page.get_drawings():
        r = g["rect"]
        if not inside(FIG10_PANEL, r) or abs((g.get("width") or 0) - 0.348) > 0.01:
            continue
        kinds = [it[0] for it in g["items"]]
        if kinds == ["re"] and g.get("fill"):
            boxes.append(r)
        elif kinds == ["l"] and abs(r.y0 - r.y1) < 0.01:
            hlines.append(r)
        elif kinds and all(k == "c" for k in kinds):
            circles.append(r)
    boxes.sort(key=lambda r: r.x0)
    header, rows = read_csv("box_plot_data.csv")
    cols = header[1:]
    drawn = []
    for col, box in zip(cols, boxes):
        v = np.array([float(r[header.index(col)]) for r in rows])
        st = box_stats(v)
        cx = 0.5 * (box.x0 + box.x1)
        med = [h for h in hlines if abs(h.x0 - box.x0) < 0.05 and abs(h.x1 - box.x1) < 0.05]
        caps = [h for h in hlines if abs(0.5 * (h.x0 + h.x1) - cx) < 0.05 and h.width < box.width]
        outs = [c for c in circles if abs(0.5 * (c.x0 + c.x1) - cx) < 0.05]
        pdf = {"q3": to_val(box.y0), "q1": to_val(box.y1), "median": to_val(med[0].y0),
               "whisker_hi": to_val(min(c.y0 for c in caps)), "whisker_lo": to_val(max(c.y0 for c in caps))}
        for k in ("q1", "median", "q3", "whisker_lo", "whisker_hi"):
            d = pdf[k] - st[k]
            rows_out.append({
                "figure": "Fig. 10c", "element": f"{col}: {k}", "file": "box_plot_data.csv",
                "plotted": 1, "file_values": len(v), "paired": 1, "agree": int(abs(d) <= BOX_TOL),
                "tolerance": f"±{BOX_TOL} %", "max_abs_diff": f"{abs(d):.1e}",
                "note": f"figure {pdf[k]:.3f}, file {st[k]:.3f}",
            })
        pdf_out = [to_val(0.5 * (c.y0 + c.y1)) for c in outs]
        rows_out.append({
            "figure": "Fig. 10c", "element": f"{col}: outliers", "file": "box_plot_data.csv",
            "plotted": len(pdf_out), "file_values": len(st["outliers"]), "paired": min(len(pdf_out), len(st["outliers"])),
            "agree": sum(any(abs(p - o) <= BOX_TOL for o in st["outliers"]) for p in pdf_out),
            "tolerance": f"±{BOX_TOL} %",
            "max_abs_diff": (f"{max(min(abs(p - o) for o in st['outliers']) for p in pdf_out):.1e}"
                             if pdf_out and st["outliers"] else ""),
            "note": f"figure {[round(p, 3) for p in pdf_out]}, file {[round(o, 3) for o in st['outliers']]}",
        })
        drawn.append((col, box, v, st))
    return page, (sy, iy), drawn


# ---------------------------------------------------------------- images
def render(page, clip):
    pix = page.get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]


def overlay_fig5(page, cal, epochs, data, cols, reproduced, title):
    sx, ix, sy, iy = cal
    clip = pymupdf.Rect(362, 94, 535, 193)
    img = render(page, clip)
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.4))
    for ax in axs:
        ax.imshow(img)
        ax.axis("off")
    axs[0].set_title("Fig. 5c as published")
    for col in cols:
        x = ((epochs - ix) / sx - clip.x0) * ZOOM
        y = ((data[col] - iy) / sy - clip.y0) * ZOOM
        colour = "red" if reproduced[col] else "blue"
        axs[1].plot(x, y, color=colour, lw=0.5)
    axs[1].plot([], [], color="red", lw=1, label="file values reproduced by np.random.seed(42) recipe")
    axs[1].legend(loc="center right", fontsize=8)
    axs[1].set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "figure_5c_overlay.png"), dpi=110)
    plt.close(fig)


def overlay_fig10(page, cal, drawn, title):
    sy, iy = cal
    clip = pymupdf.Rect(414, 104, 535, 262)
    img = render(page, clip)
    to_px = lambda v: ((v - iy) / sy - clip.y0) * ZOOM  # noqa: E731
    fig, axs = plt.subplots(1, 2, figsize=(11, 6.5))
    for ax in axs:
        ax.imshow(img)
        ax.axis("off")
    axs[0].set_title("Fig. 10c as published")
    for col, box, v, st in drawn:
        x0, x1 = (box.x0 - clip.x0) * ZOOM, (box.x1 - clip.x0) * ZOOM
        cx = 0.5 * (x0 + x1)
        for val in v:
            axs[1].plot([x0 - 25, x0 - 5], [to_px(val)] * 2, color="red", lw=1.2)
        for k in ("q1", "median", "q3"):
            axs[1].plot([cx], [to_px(st[k])], marker="o", mfc="none", mec="black", ms=7, mew=1.2)
        axs[1].plot([cx, cx], [to_px(st["whisker_lo"]), to_px(st["whisker_hi"])], color="black", lw=0.8, ls=":")
        for k in ("whisker_lo", "whisker_hi"):
            axs[1].plot([cx - 12, cx + 12], [to_px(st[k])] * 2, color="black", lw=1.2)
    axs[1].plot([], [], color="red", lw=1.2, label="each run value in box_plot_data.csv")
    axs[1].plot([], [], marker="o", mfc="none", mec="black", ls="none", label="Q1, median, Q3 recomputed from the file")
    axs[1].plot([], [], color="black", lw=1.2, label="whisker ends recomputed (1.5 x IQR)")
    axs[1].legend(loc="upper right", fontsize=7)
    axs[1].set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "figure_10c_overlay.png"), dpi=110)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open("compare.csv", newline="", encoding="utf-8") as fh:
        cmp_rows = list(csv.DictReader(fh))
    rows_out = []
    page5, cal5, epochs, data, cols = compare_fig5(rows_out)
    reproduced = {c: any(r["file"] == "ablation_study_loss_curves.csv" and r["column"] == c for r in cmp_rows) for c in cols}
    page10, cal10, drawn = compare_fig10(rows_out)

    fields = ["figure", "element", "file", "plotted", "file_values", "paired", "agree", "tolerance", "max_abs_diff", "note"]
    with open("figure_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)

    f5 = [r for r in rows_out if r["figure"] == "Fig. 5c"]
    n_pair, n_agree = sum(r["paired"] for r in f5), sum(r["agree"] for r in f5)
    t5 = (f"Fig. 5c: {n_agree:,} of {n_pair:,} plotted vertices at whole epochs equal a file value "
          f"(±{LOSS_TOL} loss)")
    f10 = [r for r in rows_out if r["figure"] == "Fig. 10c"]
    t10 = (f"Fig. 10c: {sum(r['agree'] for r in f10)} of {sum(r['plotted'] for r in f10)} plotted box elements "
           f"equal the file's statistics (±{BOX_TOL} %)")
    overlay_fig5(page5, cal5, epochs, data, cols, reproduced, t5)
    overlay_fig10(page10, cal10, drawn, t10)
    for r in rows_out:
        print(f"{r['figure']:9s} {r['element'][:52]:52s} plotted {r['plotted']:4d} paired {r['paired']:4d} "
              f"agree {r['agree']:4d} max|diff| {r['max_abs_diff']:>7s}  {r['note']}")
    print(t5)
    print(t10)


if __name__ == "__main__":
    main()
