# E13: random 10/10/80 splits, better-on-validation probe

| Graph | D | 95% interval | favors | splits with D > 0 | D, ours alone | D, liblinear alone | gain |
|---|---|---|---|---|---|---|---|
| Cora | -1.51 | [-1.83, -1.13] | no | 0/10 | +4.23 | -1.44 | +5.52 |
| CiteSeer | -4.38 | [-4.96, -3.84] | no | 0/10 | +7.12 | -4.41 | +5.62 |
| PubMed | -1.23 | [-1.36, -1.09] | no | 0/10 | -0.79 | -1.21 | +2.36 |
| AmazonComputers | -1.17 | [-1.29, -1.04] | no | 0/10 | -0.58 | -1.18 | +0.99 |
| AmazonPhoto | -0.79 | [-0.91, -0.67] | no | 0/10 | -0.70 | -0.80 | +0.59 |
| CoauthorCS | -0.54 | [-0.62, -0.44] | no | 0/10 | +0.03 | -0.51 | +1.43 |
| WikiCS | -0.81 | [-1.08, -0.46] | no | 1/10 | -0.50 | -0.94 | +0.14 |

Graphs favoring pretraining: 0 of 7. Verdict: none: the comparison holds on random splits under the same probe rule.
