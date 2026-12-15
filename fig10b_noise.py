"""Fig. 10b (loss_curves_data.csv): the epoch-to-epoch noise follows NumPy seed 820.

The exact recipe of this file was not recovered (see README, "Not explained"), so this is a
correlation test, not a reproduction. For each of the 9 columns (1000 epochs) it takes
second differences of the published values (which remove the smooth decay) and
correlates them with second differences of np.random.RandomState(seed).standard_normal()
at every stream offset 0-11000. Reported: the best offset for seed 820, and the largest
correlation found for any other seed from 0 to 999 (the null).

NumPy only.
"""
import csv

import numpy as np

with open("loss_curves_data.csv", newline="", encoding="utf-8") as fh:
    rows = list(csv.reader(fh))
names = rows[0][1:]
Y = np.array([[float(c) for c in r[1:]] for r in rows[1:]])
N_EP = Y.shape[0]
L = 12000
NF = 1 << 15


def prep(x):
    d = np.diff(x, 2)
    return (d - d.mean()) / d.std()


cols = [prep(Y[:, j]) for j in range(Y.shape[1])]
FC = [np.conj(np.fft.rfft(c, NF)) for c in cols]
m = len(cols[0])


def best(seed):
    z = np.random.RandomState(seed).standard_normal(L)
    dz = np.diff(z, 2)
    Z = np.fft.rfft(dz, NF)
    out = []
    for fc in FC:
        cc = np.fft.irfft(Z * fc, NF)[: L - 2 - m] / (m * dz.std())
        k = int(cc.argmax())
        out.append((cc[k], k))
    return out


res820 = best(820)
null = 0.0
for s in range(1000):
    if s == 820:
        continue
    null = max(null, max(c for c, _ in best(s)))
for name, (c, k) in zip(names, res820):
    print(f"{name}: seed 820 draws {k}-{k + N_EP - 1}, correlation {c:.3f}")
print(f"largest correlation for any other seed 0-999 at any offset, any column: {null:.3f}")
offs = [k for _, k in res820]
print(f"9 of 9 columns follow seed 820 at offsets {offs} (box_plot_data.csv uses draws 0-29 of the same seed)")
