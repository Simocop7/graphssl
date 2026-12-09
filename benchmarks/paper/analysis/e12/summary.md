# E12: published results under their own protocols

E12a: F = 18 of 30 cells favor the published method (M >= 1.0). 11 <= F <= 19: published results split.
Without the papers whose own baselines match none of ours (none): F = 18 of 30.
Under valsel: 9 of 23 cells with M_valsel >= 1.0.
AFGRL / WikiCS, the rule's text (row-normalized features): A = 71.55, M = +6.07, favors: True (as the code: True).
GraphMAE / Cora: A^2X at the last step 80.00 (best validation 80.00).
GraphMAE / CiteSeer: A^2X at the last step 72.00 (best validation 72.97).
GraphMAE / PubMed: A^2X at the last step 77.05 (best validation 77.05).

| Paper | Dataset | R | Â²X π_p | M | favors | Â²X valsel | Δ | X π_p |
|---|---|---|---|---|---|---|---|---|
| DGI | Cora | 82.30 | 78.20 | +4.10 | yes | 80.40 | +2.20 | 47.79 |
| DGI | CiteSeer | 71.80 | 67.32 | +4.48 | yes | 71.60 | +4.28 | 49.37 |
| DGI | PubMed | 76.80 | 74.84 | +1.96 | yes | 79.90 | +5.06 | 69.10 |
| MVGRL | Cora | 86.80 | 78.74 | +8.06 | yes | 80.40 | +1.66 | 47.77 |
| MVGRL | CiteSeer | 73.30 | 72.00 | +1.30 | yes | 71.60 | -0.40 | 61.50 |
| MVGRL | PubMed | 80.10 | 76.47 | +3.63 | yes | 79.90 | +3.43 | 67.81 |
| GRACE | Cora | 83.30 | 82.09 | +1.21 | yes | nan | +nan | 64.55 |
| GRACE | CiteSeer | 72.10 | 69.88 | +2.22 | yes | nan | +nan | 64.67 |
| GRACE | PubMed | 86.70 | 86.45 | +0.25 |  | nan | +nan | 84.67 |
| GCA | WikiCS | 78.35 | 78.63 | -0.28 |  | 79.61 | +0.98 | 71.96 |
| GCA | AmazonComputers | 87.85 | 80.54 | +7.31 | yes | 89.34 | +8.80 | 74.22 |
| GCA | AmazonPhoto | 92.53 | 90.35 | +2.18 | yes | 93.26 | +2.91 | 79.12 |
| GCA | CoauthorCS | 93.10 | 92.50 | +0.60 |  | 93.37 | +0.87 | 89.79 |
| BGRL | WikiCS | 79.98 | 79.63 | +0.35 |  | nan | +nan | 72.50 |
| BGRL | AmazonComputers | 90.34 | 90.07 | +0.27 |  | nan | +nan | 80.71 |
| BGRL | AmazonPhoto | 93.17 | 93.57 | -0.40 |  | nan | +nan | 89.03 |
| BGRL | CoauthorCS | 93.31 | 92.96 | +0.35 |  | nan | +nan | 92.67 |
| CCA-SSG | Cora | 84.20 | 80.63 | +3.57 | yes | 80.40 | -0.23 | 60.29 |
| CCA-SSG | CiteSeer | 73.10 | 73.31 | -0.21 |  | 71.60 | -1.71 | 61.50 |
| CCA-SSG | PubMed | 81.60 | 78.61 | +2.99 | yes | 79.90 | +1.29 | 72.68 |
| CCA-SSG | AmazonComputers | 88.74 | 89.31 | -0.57 |  | 89.92 | +0.60 | 81.02 |
| CCA-SSG | AmazonPhoto | 93.14 | 93.19 | -0.05 |  | 93.13 | -0.06 | 87.58 |
| CCA-SSG | CoauthorCS | 93.31 | 92.65 | +0.66 |  | 92.73 | +0.08 | 91.96 |
| GraphMAE | Cora | 84.20 | 80.00 | +4.20 | yes | 80.40 | +0.40 | 53.23 |
| GraphMAE | CiteSeer | 73.40 | 72.97 | +0.43 |  | 71.60 | -1.37 | 61.46 |
| GraphMAE | PubMed | 81.10 | 77.05 | +4.05 | yes | 79.90 | +2.85 | 71.00 |
| AFGRL | WikiCS | 77.62 | 73.77 | +3.85 | yes | 79.63 | +5.86 | 72.09 |
| AFGRL | AmazonComputers | 89.88 | 85.25 | +4.63 | yes | 89.88 | +4.63 | 80.19 |
| AFGRL | AmazonPhoto | 93.22 | 92.18 | +1.04 | yes | 92.94 | +0.76 | 86.79 |
| AFGRL | CoauthorCS | 93.27 | 92.18 | +1.09 | yes | 92.73 | +0.55 | 91.77 |

Calibration (|ours − reported| <= 2.0 matches):

| Paper | Dataset | Row | Reported | Ours | Diff |
|---|---|---|---|---|---|
| DGI | Cora | raw features | 47.90 | 47.79 | -0.11 |
| DGI | CiteSeer | raw features | 49.30 | 49.37 | +0.07 |
| DGI | PubMed | raw features | 69.10 | 69.10 | -0.00 |
| GRACE | Cora | raw features | 64.80 | 64.55 | -0.25 |
| GRACE | CiteSeer | raw features | 64.60 | 64.67 | +0.07 |
| GRACE | PubMed | raw features | 84.80 | 84.67 | -0.13 |
| GCA | WikiCS | raw features | 71.98 | 71.96 | -0.02 |
| GCA | AmazonComputers | raw features | 73.81 | 74.22 | +0.41 |
| GCA | AmazonPhoto | raw features | 78.53 | 79.12 | +0.59 |
| GCA | CoauthorCS | raw features | 90.37 | 89.79 | -0.58 |
| BGRL | WikiCS | Random-Init | 78.95 | 78.95 | -0.00 |
| BGRL | AmazonComputers | Random-Init | 86.46 | 87.03 | +0.57 |
| BGRL | AmazonPhoto | Random-Init | 92.08 | 91.53 | -0.55 |
| BGRL | CoauthorCS | Random-Init | 91.64 | 91.59 | -0.05 |
| DGI | Cora | Random-Init | 69.30 | 68.68 | -0.62 |
| DGI | CiteSeer | Random-Init | 61.90 | 61.95 | +0.05 |
| DGI | PubMed | Random-Init | 69.60 | 69.77 | +0.17 |

E12c: restricted: GraphMAE, CCA-SSG exceed A2X on 2+ of 3 graphs.

| Method | Dataset | R | π_p trained | official probe | G π_p | Â²X π_p | adv π_p | valsel trained | G valsel | Â²X valsel | D_off [95%] | favors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DGI | Cora | 82.3 | 81.94 | 81.94 | +13.25 | 78.20 | +3.73 | 82.67 | +9.55 | 80.40 | +2.27 [+1.96, +2.57] | yes |
| DGI | CiteSeer | 71.8 | 71.90 | 71.88 | +9.96 | 67.32 | +4.58 | 72.58 | +8.22 | 71.60 | +0.98 [+0.63, +1.33] |  |
| DGI | PubMed | 76.8 | 76.90 | 76.90 | +7.13 | 74.84 | +2.06 | 80.22 | +9.01 | 79.90 | +0.32 [+0.01, +0.58] |  |
| GraphMAE | Cora | 84.2 | 83.71 | 83.07 | +9.71 | 80.00 | +3.71 | 83.48 | +7.17 | 80.40 | +3.08 [+2.88, +3.26] | yes |
| GraphMAE | CiteSeer | 73.4 | 73.07 | 72.78 | +10.48 | 72.97 | +0.09 | 71.97 | +8.54 | 71.60 | +0.37 [-0.14, +0.83] |  |
| GraphMAE | PubMed | 81.1 | 80.64 | 80.67 | +3.21 | 77.05 | +3.59 | 81.01 | +3.24 | 79.90 | +1.11 [+0.83, +1.36] | yes |
| CCA-SSG | Cora | 84.2 | 83.54 | 83.54 | +12.51 | 80.63 | +2.91 | 83.12 | +7.48 | 80.40 | +2.72 [+2.18, +3.17] | yes |
| CCA-SSG | CiteSeer | 73.1 | 72.98 | 73.04 | +6.75 | 73.31 | -0.34 | 72.57 | +6.32 | 71.60 | +0.97 [+0.15, +1.73] |  |
| CCA-SSG | PubMed | 81.6 | 81.12 | 81.15 | +7.14 | 78.61 | +2.51 | 80.97 | +5.77 | 79.90 | +1.07 [+0.86, +1.30] | yes |

AFGRL released embeddings (its 20 splits):

| Dataset | R | π_p | Â²X π_p | valsel | Â²X valsel |
|---|---|---|---|---|---|
| AmazonComputers | 89.88 | 89.81 | 85.25 | 90.36 | 89.88 |
| CoauthorCS | 93.27 | 93.28 | 92.18 | 93.23 | 92.73 |
