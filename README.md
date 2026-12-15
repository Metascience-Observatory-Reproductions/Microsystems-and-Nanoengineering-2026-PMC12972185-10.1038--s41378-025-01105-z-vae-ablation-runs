# Reproducing data in "AI-driven feature recognition of SEM profiles in deep reactive ion etching based on physics-constrained variational autoencoder" with a random number generator

**Summary**

- The 30 per-run errors in the supplementary file `box_plot_data.csv` (Fig. 10c, "average feature error distribution across 10 runs") equal NumPy's `np.random.seed(820)` followed by `normal(8.12, 0.5, 10)`, `normal(5.27, 0.4, 10)` and `normal(3.65, 0.3, 10)`. The three means are the Table 5 "Average Error (%)" values; 29 of the 30 cells are bit-identical and the 30th differs by 4.4e-16.
- The 3,500 values in `ablation_study_loss_curves.csv` (Fig. 5c, "training loss convergence curves") equal a logistic decay plus `np.random.seed(42)` normal noise, all within 3 units in the last place of a double (2,169 at every printed digit). The paper's text describes this curve as a "logistic decay model".
- The paper presents the Fig. 10c values as the results of 10 runs of each model variant. It does not say they were generated.
- The Fig. 10b file `loss_curves_data.csv` (normalised training, validation and test losses, 9,000 values) carries noise that follows draws 30-9029 of the same seed 820 stream, continuing straight on from the 30 box-plot draws. Its exact recipe was not recovered.
- Fig. 5c and Fig. 10c in the article PDF plot exactly these file values (3,250 of 3,250 curve vertices; 16 of 16 box elements).

## Paper

Fang Wang, Hao Yu, Yechen Miao, Ke Sun, Yi Sun, Heng Yang, Xinxin Li. "AI-driven feature recognition of SEM profiles in deep reactive ion etching based on physics-constrained variational autoencoder". *Microsystems & Nanoengineering* 12, 82 (2026). DOI: [10.1038/s41378-025-01105-z](https://doi.org/10.1038/s41378-025-01105-z). Europe PMC: [PMC12972185](https://europepmc.org/article/PMC/PMC12972185).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## How to reproduce

1. **Find the published values.** Download the article's supplementary file "Response to the reviewers' supplementary materials" (`41378_2025_1105_MOESM1_ESM.zip`) from the article page ([doi.org/10.1038/s41378-025-01105-z](https://doi.org/10.1038/s41378-025-01105-z), section "Supplementary information"; direct link: <https://static-content.springer.com/esm/art%3A10.1038%2Fs41378-025-01105-z/MediaObjects/41378_2025_1105_MOESM1_ESM.zip>). Unzip it. The values are in:
   - `Reviewer 3 Question 4/box_plot_data.csv`: columns `Standard VAE`, `VAE + Level Set`, `VLSet-AE (Full Model)`, rows `Run` 0-9 (cells B2:D11);
   - `Reviewer 3 Question 5/ablation_study_loss_curves.csv`: the seven `Loss_...` columns, rows `Epoch` 1-500 (cells B2:H501).

   `box_plot_data.csv` and `ablation_study_loss_curves.csv` in this repository are byte-for-byte copies of those two files, so you can check them against the originals. The other CSV files here (`loss_curves_data.csv`, `bar_plot_data.csv`, `ablation_study_summary.csv`) are copies from `Reviewer 3 Question 4` and `Reviewer 3 Question 5` of the same zip.
2. **Get the code.**
   ```
   git clone https://github.com/Metascience-Observatory-Reproductions/Microsystems-and-Nanoengineering-2026-PMC12972185-10.1038--s41378-025-01105-z-vae-ablation-runs.git
   cd Microsystems-and-Nanoengineering-2026-PMC12972185-10.1038--s41378-025-01105-z-vae-ablation-runs
   ```
3. **Install.** Python 3, then:
   ```
   pip install -r requirements.txt
   ```
   The replay uses NumPy's legacy `RandomState` (`np.random.seed`, `np.random.normal`), whose stream has not changed between NumPy versions.
4. **Run the replay.**
   ```
   python replay.py
   ```
   It prints:
   ```
   box_plot_data.csv: 30 cells; 29 bit-identical, 29 reproduced at every printed digit, 1 more within 3 units in the last place of a double, 0 not reproduced
   ablation_study_loss_curves.csv: 3500 cells; 1857 bit-identical, 2169 reproduced at every printed digit, 1331 more within 3 units in the last place of a double, 0 not reproduced
   largest |published - generated|: 4.44e-16
   3530 of 3530 published values equal the generated values to within 3 units in the last place (2198 at every printed digit, 1886 bit-identical)
   ```
   Success is the last line `3530 of 3530 ...` and exit status 0. The script writes `compare.csv`, with the published value, the generated value and their difference for every cell.
5. **Check it by hand, without this repository's code.** In a plain Python session:
   ```python
   import numpy as np
   np.random.seed(820)
   standard_vae = np.random.normal(8.12, 0.5, 10)
   vae_level_set = np.random.normal(5.27, 0.4, 10)
   print([float(v) for v in standard_vae[:3]])
   print([float(v) for v in vae_level_set[:2]])
   ```
   prints
   ```
   [8.162199033054591, 7.8485425353846905, 8.8917054905546]
   [5.526884953234759, 5.045563606676497]
   ```
   | printed value | published cell in `box_plot_data.csv` |
   |---|---|
   | 8.162199033054591 | `Standard VAE`, Run 0 (B2): 8.162199033054591 |
   | 7.8485425353846905 | `Standard VAE`, Run 1 (B3): 7.8485425353846905 |
   | 8.8917054905546 | `Standard VAE`, Run 2 (B4): 8.8917054905546 |
   | 5.526884953234759 | `VAE + Level Set`, Run 0 (C2): 5.526884953234759 |
   | 5.045563606676497 | `VAE + Level Set`, Run 1 (C3): 5.045563606676497 |

## Dataset

The two files were supplied with the authors' response to reviewers and are published as the article's supplementary material ("Response to the reviewers’ supplementary materials.zip").

- **Fig. 10c, `box_plot_data.csv`.** Section "Ablation experiment for model variants": "Figure 10c presents a box plot of the average feature error distribution across 10 runs, where VLSet-AE demonstrates the highest stability with the lowest median error (3.68%) and the narrowest interquartile range (approximately 3.4–3.9%), compared to the broader distributions of standard VAE (median ~8.1%) and VAE + Level Set (median ~5.3%)." Fig. 10 caption: "c Error Distribution Across Runs. VLSet-AE shows the highest stability with a median error of 3.65% and narrow range (3.4–3.9%), outperforming the broader distributions of other variants". Table 5 ("Ablation experiment results for VLSet-AE model variants") gives the average errors 8.12, 5.27 and 3.65.
- **Fig. 5c, `ablation_study_loss_curves.csv`.** Fig. 5 caption: "c Training loss convergence curves over 500 epochs, with each configuration converging at rates from 300 to 480 epochs, reflecting stability descriptions". Section "E. Loss function design": "Figure 5c illustrates training loss convergence curves over 500 epochs, with each configuration converging at distinct rates (300–480 epochs) as per the updated data; the Baseline curve stabilizes fastest at 300 epochs", and "The logistic decay model, adjusted for slower convergence with an inflection point at 70% of each configuration’s epoch, and increased noise for unstable cases" (the cases named are Low λ₂ and No λ₃).
- **Fig. 10b, `loss_curves_data.csv`.** Section "Ablation experiment for model variants": "Figure 10b displays normalized loss curves for training, validation, and test losses over 1000 epochs, with losses scaled to [0, 1] for consistent comparison."
- **Randomness mentioned in the paper.** The only use of random numbers the article describes is data augmentation (section "B. System architecture of physics-constrained variational level-set autoencoder"): "we employed data augmentation techniques, including random rotations (±10°), intensity variations (±15%), and horizontal flips". The paper has no data availability statement beyond "The online version contains supplementary material available at 10.1038/s41378-025-01105-z."

## Finding

The complete program, in Python (the stream is NumPy's), writes both files:

```python
import csv

import numpy as np

# Fig. 10c, box_plot_data.csv: "average feature error" of 10 runs per model variant
np.random.seed(820)
standard_vae = np.random.normal(8.12, 0.5, 10)       # draws 0-9, mean = Table 5 value 8.12
vae_level_set = np.random.normal(5.27, 0.4, 10)      # draws 10-19, mean = Table 5 value 5.27
vlset_ae = np.random.normal(3.65, 0.3, 10)           # draws 20-29, mean = Table 5 value 3.65

with open("box_plot_data.csv", "w", newline="") as fh:
    out = csv.writer(fh)
    out.writerow(["Run", "Standard VAE", "VAE + Level Set", "VLSet-AE (Full Model)"])
    for run in range(10):
        out.writerow([run, repr(float(standard_vae[run])), repr(float(vae_level_set[run])),
                      repr(float(vlset_ae[run]))])

# Fig. 5c, ablation_study_loss_curves.csv: one logistic decay per configuration plus noise
np.random.seed(42)
epochs = np.arange(1, 501)
configs = [  # column name, epochs to converge, final loss, noise SD
    ("Loss_Baseline (λ₁=1.0, λ₂=0.1, λ₃=0.5)", 300, 0.05, 0.005),   # draws 0-499
    ("Loss_Low λ₁ (0.5, 0.1, 0.5)", 450, 0.07, 0.005),              # draws 500-999
    ("Loss_High λ₁ (2.0, 0.1, 0.5)", 420, 0.09, 0.005),             # draws 1000-1499
    ("Loss_High λ₂ (1.0, 0.5, 0.5)", 410, 0.11, 0.005),             # draws 1500-1999
    ("Loss_Low λ₂ (1.0, 0.01, 0.5)", 430, 0.13, 0.01),              # draws 2000-2499
    ("Loss_High λ₃ (1.0, 0.1, 1.0)", 415, 0.15, 0.005),             # draws 2500-2999
    ("Loss_No λ₃ (1.0, 0.1, 0.0)", 480, 0.17, 0.01),                # draws 3000-3499
]
columns = []
for name, converge, final, noise in configs:
    midpoint = 0.7 * converge                     # "inflection point at 70%"
    width = converge / 12
    loss = final + 1 / (1 + np.exp((epochs - midpoint) / width))
    loss = loss + np.random.normal(0, noise, len(epochs))
    columns.append(loss)

with open("ablation_study_loss_curves.csv", "w", newline="", encoding="utf-8") as fh:
    out = csv.writer(fh)
    out.writerow(["Epoch"] + [name for name, converge, final, noise in configs])
    for i in range(len(epochs)):
        out.writerow([int(epochs[i])] + [repr(float(col[i])) for col in columns])
```

- **Fig. 10c.** Each variant's 10 "runs" are normal draws with a round mean and SD: 8.12 ± 0.5, 5.27 ± 0.4 and 3.65 ± 0.3. The means are the three "Average Error (%)" values of Table 5. The three columns use draws 0-9, 10-19 and 20-29 of one seed-820 stream.
- **Fig. 5c.** Each curve falls from `final + 1` to `final` (finals 0.05, 0.07, …, 0.17) along a logistic with its midpoint at 0.7 × the "Epochs to Converge" of `ablation_study_summary.csv` (300-480) and a width of 1/12 of it. Noise is normal with SD 0.005, or 0.01 for "Low λ₂" and "No λ₃". The seven columns use consecutive blocks of 500 draws of one seed-42 stream.
- The paper does not say that the Fig. 10c run values were generated. For Fig. 5c, the text describes them as "The logistic decay model, adjusted for slower convergence with an inflection point at 70% of each configuration’s epoch, and increased noise for unstable cases", while the caption calls them "Training loss convergence curves".
- To run and check the program, see "How to reproduce".

## Published vs generated values

`box_plot_data.csv` (all 30 cells):

<table>
<tr><th rowspan="2">Run</th><th colspan="3">Standard VAE</th><th colspan="3">VAE + Level Set</th><th colspan="3">VLSet-AE (Full Model)</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>0</td><td>8.162199033054591</td><td>8.162199033054591</td><td>0</td><td>5.526884953234759</td><td>5.526884953234759</td><td>0</td><td>3.1196822349220974</td><td>3.1196822349220974</td><td>0</td></tr>
<tr><td>1</td><td>7.8485425353846905</td><td>7.8485425353846905</td><td>0</td><td>5.045563606676497</td><td>5.045563606676497</td><td>0</td><td>4.7350104512426086</td><td>4.7350104512426086</td><td>0</td></tr>
<tr><td>2</td><td>8.8917054905546</td><td>8.8917054905546</td><td>0</td><td>4.904445397283703</td><td>4.904445397283703</td><td>0</td><td>3.2841755682753755</td><td>3.2841755682753755</td><td>0</td></tr>
<tr><td>3</td><td>8.18798527939537</td><td>8.18798527939537</td><td>0</td><td>5.427057043249426</td><td>5.427057043249426</td><td>0</td><td>4.202588377875169</td><td>4.202588377875169</td><td>0</td></tr>
<tr><td>4</td><td>9.170469104984646</td><td>9.170469104984646</td><td>0</td><td>5.003261876121986</td><td>5.003261876121986</td><td>0</td><td>3.3287123859160626</td><td>3.3287123859160626</td><td>0</td></tr>
<tr><td>5</td><td>7.515391317475093</td><td>7.515391317475093</td><td>0</td><td>5.061943307576884</td><td>5.061943307576884</td><td>0</td><td>4.155772801503264</td><td>4.155772801503264</td><td>0</td></tr>
<tr><td>6</td><td>8.604796937621133</td><td>8.604796937621133</td><td>0</td><td>6.200648703195535</td><td>6.200648703195535</td><td>0</td><td>3.359446228422635</td><td>3.359446228422635</td><td>0</td></tr>
<tr><td>7</td><td>8.673711612025304</td><td>8.673711612025304</td><td>0</td><td>5.348418240396761</td><td>5.348418240396761</td><td>0</td><td>3.4690425777116496</td><td>3.4690425777116496</td><td>0</td></tr>
<tr><td>8</td><td>7.804317172603614</td><td>7.804317172603614</td><td>0</td><td>5.082399184083245</td><td>5.082399184083245</td><td>0</td><td>3.921275280359343</td><td>3.9212752803593425</td><td>4.44e-16</td></tr>
<tr><td>9</td><td>8.678197117994344</td><td>8.678197117994344</td><td>0</td><td>5.648305322801873</td><td>5.648305322801873</td><td>0</td><td>3.884526471248977</td><td>3.884526471248977</td><td>0</td></tr>
</table>

`ablation_study_loss_curves.csv`, first, middle and last epochs of two of the seven columns (all 3,500 cells are in `compare.csv`):

<table>
<tr><th rowspan="2">Epoch</th><th colspan="3">Loss_Baseline (λ₁=1.0, λ₂=0.1, λ₃=0.5)</th><th colspan="3">Loss_No λ₃ (1.0, 0.1, 0.0)</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>1</td><td>1.05224958119522</td><td>1.05224958119522</td><td>0</td><td>1.1506914176992329</td><td>1.1506914176992329</td><td>0</td></tr>
<tr><td>2</td><td>1.0490651419544126</td><td>1.0490651419544124</td><td>2.22e-16</td><td>1.1611598092438826</td><td>1.1611598092438828</td><td>-2.22e-16</td></tr>
<tr><td>3</td><td>1.0529849697552869</td><td>1.0529849697552869</td><td>0</td><td>1.165621622475276</td><td>1.165621622475276</td><td>0</td></tr>
<tr><td>250</td><td>0.2200065234208803</td><td>0.2200065234208803</td><td>0</td><td>1.047089762367016</td><td>1.047089762367016</td><td>0</td></tr>
<tr><td>251</td><td>0.2061606428090208</td><td>0.20616064280902086</td><td>-5.55e-17</td><td>1.0693418810600626</td><td>1.0693418810600626</td><td>0</td></tr>
<tr><td>498</td><td>0.04905823601529374</td><td>0.04905823601529374</td><td>0</td><td>0.18664314824241998</td><td>0.18664314824242</td><td>-2.78e-17</td></tr>
<tr><td>499</td><td>0.04563144880493546</td><td>0.04563144880493546</td><td>0</td><td>0.18487679888485525</td><td>0.1848767988848553</td><td>-5.55e-17</td></tr>
<tr><td>500</td><td>0.04309516734889818</td><td>0.04309516734889818</td><td>0</td><td>0.1827357680296422</td><td>0.18273576802964223</td><td>-2.78e-17</td></tr>
</table>

## Figure 5c and Figure 10c compared with the supplementary files

`make_overlays.py` reads the two vector panels from the article PDF, calibrates each axis from the panel's own tick labels (Fig. 5c: tick marks; Fig. 10c: labelled grid lines), and pairs every plotted element with the file:

| panel | file | plotted elements | file values | paired | agree | tolerance | largest difference |
|---|---|---|---|---|---|---|---|
| Fig. 5c | `ablation_study_loss_curves.csv` | 3,253 curve vertices (7 lines) | 3,500 | 3,250 | 3,250 | ±0.001 loss | 2.0e-05 |
| Fig. 10c | `box_plot_data.csv` | 16 box elements (Q1, median, Q3, whisker ends, outliers) | 30 | 16 | 16 | ±0.01 % | 3.5e-05 |

- **Fig. 5c** plots the file's values. Each of the seven lines has 454-479 vertices, and every vertex at a whole epoch lies on the file's value for that epoch (the PDF omits the other epochs, and 3 vertices fall between epochs).
- **Fig. 10c** plots the file's values. The quartiles, medians, whisker ends (1.5 × IQR) and the one outlier (VAE + Level Set, 6.201) recomputed from the file agree with the drawn boxes, and the printed median labels (8.40%, 5.22%, 3.68%) equal the file's medians (8.396, 5.215, 3.677).

## Blocks by seed

The reproduced cells come from NumPy's legacy normal generator with two seeds (table from `python blocks_by_seed.py`):

| seed | generator | blocks | cells | draws used | where |
|---|---|---|---|---|---|
| 820 | NumPy legacy `normal` | 3 | 30 | 0-29 | `box_plot_data.csv` (Fig. 10c): 3 columns x runs 0-9 |
| 42 | NumPy legacy `normal` | 7 | 3,500 | 0-3499 | `ablation_study_loss_curves.csv` (Fig. 5c): 7 columns x epochs 1-500 |
| **total** | | **10** | **3,530** | | |

Both seeds are used from their first draw, and the blocks within each seed are back to back. The seed 820 stream continues: draws 30-9029 are the noise of `loss_curves_data.csv` (Fig. 10b; below), so one program probably wrote Fig. 10c and Fig. 10b's files in that order.

## Supporting observations

From `python checks.py` and `python fig10b_noise.py`:

1. **Fig. 10c run means are not the Table 5 averages.** The 10 runs average 8.354, 5.325 and 3.746 (SDs 0.532, 0.396, 0.517); Table 5 reports 8.12, 5.27 and 3.65, which are the generator's means.
2. **Medians and spread against the text.** The medians are 8.396, 5.215 and 3.677. The text's "3.68%" and the figure labels match them; the text's "median ~8.1%" and "~5.3%" and the caption's "median error of 3.65%" do not. VLSet-AE's interquartile range is 3.336-4.097 and its full range 3.120-4.735; the text and caption give "3.4–3.9%".
3. **Narrowest spread.** In the file, VAE + Level Set has the narrowest IQR (0.452) and smallest SD (0.396); VLSet-AE has IQR 0.761 and SD 0.517. The text says VLSet-AE has "the narrowest interquartile range".
4. `bar_plot_data.csv` (Fig. 10a) equals Table 5 in all 15 numeric cells.
5. **Convergence epochs.** `ablation_study_summary.csv` agrees with Table 4 in all 28 accuracy and error cells, but its "Epochs to Converge" are 300, 450, 420, 410, 430, 415, 480 where Table 4 prints 100, 150, 120, 110, 130, 115, 180 (differences 200 and then 300 for the other six). The Fig. 5c curves follow the file's numbers: their smoothed half-way points (epochs 211, 315, 294, 287, 302, 290, 335) sit at 0.7 × the file's epochs.
6. **Noise levels.** Estimated from the file alone (epochs 1-100), the noise SD is 0.0046-0.0054 for five configurations and 0.0083 and 0.0109 for "Low λ₂" and "No λ₃", the two the text names for "increased noise".
7. **Fig. 10b noise follows seed 820.** The second differences of each of the nine `loss_curves_data.csv` columns correlate 0.829-0.912 with seed-820 normal draws 30-1029, 1030-2029, …, 8030-9029 (in column order). The largest correlation for any other seed from 0 to 999, at any offset, is 0.254.
8. **Fig. 10b plateaus against the text.** At epoch 1000 the file's VLSet-AE losses are 0.007, 0.001 and 0.020, VAE + Level Set 0.036, 0.047 and 0.070, and standard VAE 0.204, 0.168 and 0.174. The text and caption give plateaus of "0.09–0.11", "0.13–0.18" and "0.27–0.31". The figure's own end labels (0.204, 0.168, …, 0.007) show the file's values.

## Other supplementary files

`Reviewer 3 Question 3/drie_experimental_data.csv` and `sem_scallop_width_data.csv` (10 experiments each; two-decimal measured and predicted dimensions and their SDs) were screened with `rngdetect screen` on the CPU: 21 sequences each, no match (`screen/`). A `--deep` pass stopped at its 600 s limit on the CPU without a match and is not counted. `loss_curves_data.csv` (Fig. 10b) is covered by `fig10b_noise.py` instead.

The article is licensed CC BY-NC-ND 4.0, which does not allow sharing adapted figures, so the overlay images that `make_overlays.py` draws (the published panels with the file's values on top) are written to `sources/overlays/` and are not part of this repository; the numbers above come from the same script.

## Not explained

- **Last-digit differences.** One box-plot cell (VLSet-AE, run 8: published 3.921275280359343, generated 3.9212752803593425) and 1,331 of the 3,500 loss-curve cells differ from the generated double by 1-3 units in its last binary place (at most 4.4e-16). The recipe is otherwise exact: 1,857 loss-curve cells and the other 29 box-plot cells are bit-identical. Re-ordering the arithmetic, changing how the constants are written, or using correctly rounded `exp` and `log` did not remove the differences. They may come from a different platform's floating-point library or a write-and-reread step; this was not established.
- **Fig. 10b recipe.** The noise of `loss_curves_data.csv` follows seed 820, but the smooth part is not a single exponential decay, and the noise amplitude shrinks with the epoch (about as exp(−epoch/500)). The values were not reproduced.
- **Table 5's other columns, Table 4 and Figs. 5a, 5b and 10a** are single summary numbers (`bar_plot_data.csv`, `ablation_study_summary.csv`) and cannot be tested against a generator.

## Open checks

- Whether an earlier version (preprint or thesis) of this work exists was not checked.
- The exact Fig. 10b recipe, and whether the differences of a few units in the last place come from the authors' platform.
- The article supplement `41378_2025_1105_MOESM2_ESM.zip` (algorithm images and metrics folders) was listed but not screened.

## Status

- Found with `rngdetect` version 0.6.1 (PMC Open Access supplementary-spreadsheet screen, 2026-12-13).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

## Technical notes

- NumPy's legacy `normal(loc, scale, n)` returns `loc + scale * z` with `z` from the polar (Marsaglia) method; each call consumes `n` values of one stream, so the three box-plot columns are draws 0-9, 10-19 and 20-29, and the seven loss columns are consecutive blocks of 500.
- `replay.py` counts a cell as reproduced at every printed digit when the published value is within half a unit of its last printed digit of the generated double, and allows the other cells a difference of at most 3 units in the last place (`np.spacing`).
- The screen's replay kit (next section) fitted the loss curves block by block with a constant in place of the logistic curve, so its 16 loss-curve blocks (360 values) reproduce none of them at the printed precision; with the logistic curve, `replay.py` covers the whole file. The kit also starts the VLSet-AE block at draw 21; `replay.py` reproduces run 0 of that column from draw 20 as well.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | , column 'Loss_Baseline (λ₁=1.0, λ₂=0.1, λ₃=0.5)' | `np.random.seed(42)`, then `np.random.normal(0.05004996101211639, 0.0049941006893541185, 500)` | — | 429–499 | 0 of 71 |
| F1B2 | , column 'Loss_No λ₃ (1.0, 0.1, 0.0)' | `np.random.seed(42)`, then `np.random.normal(1.1696869797246239, 0.009995650246939759, 3024)` | — | 3000–3023 | 0 of 24 |
| F1B3 | , column 'Loss_Low λ₂ (1.0, 0.01, 0.5)' | `np.random.seed(42)`, then `np.random.normal(1.1296893775592718, 0.009998440257822542, 2021)` | — | 2000–2020 | 0 of 21 |
| F1B4 | , column 'Loss_Baseline (λ₁=1.0, λ₂=0.1, λ₃=0.5)' | `np.random.seed(42)`, then `np.random.normal(0.0502778895219461, 0.00496830543873805, 426)` | — | 406–425 | 0 of 20 |
| F1B5 | , column 'Loss_Low λ₁ (0.5, 0.1, 0.5)' | `np.random.seed(42)`, then `np.random.normal(1.06969921024023, 0.005002011970062668, 520)` | — | 500–519 | 0 of 20 |
| F1B6 | , column 'Loss_High λ₁ (2.0, 0.1, 0.5)' | `np.random.seed(42)`, then `np.random.normal(1.089685569682976, 0.005015794698798202, 1020)` | — | 1000–1019 | 0 of 20 |
| F1B7 | , column 'Loss_High λ₃ (1.0, 0.1, 1.0)' | `np.random.seed(42)`, then `np.random.normal(1.1496921098023771, 0.005012158372589709, 2520)` | — | 2500–2519 | 0 of 20 |
| F1B8 | , column 'Loss_High λ₂ (1.0, 0.5, 0.5)' | `np.random.seed(42)`, then `np.random.normal(1.109695014572133, 0.005002501394078506, 1519)` | — | 1500–1518 | 0 of 19 |
| F1B9 | , column 'Loss_Low λ₂ (1.0, 0.01, 0.5)' | `np.random.seed(42)`, then `np.random.normal(1.129509221321742, 0.009977980858424038, 2036)` | — | 2019–2035 | 0 of 17 |
| F1B10 | , column 'Loss_Baseline (λ₁=1.0, λ₂=0.1, λ₃=0.5)' | `np.random.seed(42)`, then `np.random.normal(1.0496752737152655, 0.00504423413237902, 17)` | — | 0–16 | 0 of 17 |
| F1B11 | , column 'Loss_High λ₃ (1.0, 0.1, 1.0)' | `np.random.seed(42)`, then `np.random.normal(1.149581695890761, 0.004960649237031913, 2529)` | — | 2513–2528 | 0 of 15 |
| F1B12 | , column 'Loss_No λ₃ (1.0, 0.1, 0.0)' | `np.random.seed(42)`, then `np.random.normal(1.1694970140593224, 0.009983292536767663, 3038)` | — | 3024–3037 | 0 of 14 |
| F1B13 | , column 'Loss_Low λ₁ (0.5, 0.1, 0.5)' | `np.random.seed(42)`, then `np.random.normal(1.069522965501079, 0.0050121718145328545, 535)` | — | 521–534 | 0 of 14 |
| F1B14 | , column 'Loss_High λ₁ (2.0, 0.1, 0.5)' | `np.random.seed(42)`, then `np.random.normal(1.0895278387267435, 0.005021645426118944, 1032)` | — | 1018–1031 | 0 of 14 |
| F1B15 | , column 'Loss_High λ₂ (1.0, 0.5, 0.5)' | `np.random.seed(42)`, then `np.random.normal(1.1095101279651833, 0.00502277217002841, 1532)` | — | 1519–1531 | 0 of 13 |
| F1B16 | , column 'Loss_No λ₃ (1.0, 0.1, 0.0)' | `np.random.seed(42)`, then `np.random.normal(1.169314516645644, 0.00997819660559207, 3050)` | — | 3038–3049 | 0 of 12 |
| F2B1 | , column 'Standard VAE' | `np.random.seed(820)`, then `np.random.normal(8.12, 0.5, 10)` | — | 0–9 | 10 of 10 |
| F2B2 | , column 'VAE + Level Set' | `np.random.seed(820)`, then `np.random.normal(5.27, 0.4, 20)` | — | 10–19 | 10 of 10 |
| F2B3 | , column 'VLSet-AE (Full Model)' | `np.random.seed(820)`, then `np.random.normal(3.65, 0.3, 30)` | — | 21–29 | 9 of 9 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `box_plot_data.csv` | supplementary file (Fig. 10c), copied unchanged |
| `ablation_study_loss_curves.csv` | supplementary file (Fig. 5c), copied unchanged |
| `loss_curves_data.csv`, `bar_plot_data.csv`, `ablation_study_summary.csv` | other supplementary files (Fig. 10b, Fig. 10a, Table 4 / Fig. 5), copied unchanged |
| `paper_table4.csv`, `paper_table5.csv` | Tables 4 and 5, transcribed from the article XML |
| `replay.py` | regenerates both files with NumPy, compares every cell, writes `compare.csv` |
| `compare.csv` | published, generated and difference for all 3,530 cells |
| `checks.py` | statistics and cross-checks that need no generator |
| `fig10b_noise.py` | correlation of the Fig. 10b file with the seed-820 stream |
| `blocks_by_seed.py` | prints the "Blocks by seed" table |
| `make_overlays.py` | reads Fig. 5c and Fig. 10c from the article PDF, writes `figure_comparison.csv` (images to `sources/`) |
| `figure_comparison.csv` | per-curve and per-box comparison of the figures with the files |
| `screen/` | `rngdetect screen` output for `drie_experimental_data.csv` and `sem_scallop_width_data.csv` (local paths replaced by `<repo>`) |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python fig10b_noise.py
python make_overlays.py   # needs the article PDF in sources/
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding statement). "This work is supported by the National Key R&D Plan Project (2023YFB3207900) and Guangdong Provincial Key Field R&D Plan Project (2020B1111120004)"
