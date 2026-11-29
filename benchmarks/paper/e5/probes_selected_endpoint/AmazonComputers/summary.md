| Embeddings | graphssl | liblinear | kNN | Rank |
|---|---|---|---|---|
| gcn/graphcl_seed0 | 89.84 | 89.52 | 88.44 | 119.3 |
| gcn/graphcl_seed1 | 89.42 | 89.37 | 88.38 | 121.1 |
| gcn/graphcl_seed2 | 89.77 | 89.76 | 88.58 | 124.8 |
| gcn/graphcl_seed3 | 89.75 | 89.53 | 88.47 | 124.7 |
| gcn/graphcl_seed4 | 89.55 | 89.86 | 88.20 | 123.3 |
| gcn/bgrl_seed0 | 89.37 | 89.07 | 88.17 | 121.3 |
| gcn/bgrl_seed1 | 89.26 | 89.18 | 87.91 | 124.9 |
| gcn/bgrl_seed2 | 89.27 | 89.59 | 88.07 | 123.7 |
| gcn/bgrl_seed3 | 89.58 | 89.65 | 88.27 | 122.6 |
| gcn/bgrl_seed4 | 89.27 | 89.35 | 88.20 | 121.0 |
| gcn/afgrl_seed0 | 88.65 | 88.83 | 87.60 | 133.0 |
| gcn/afgrl_seed1 | 88.58 | 88.77 | 87.08 | 135.3 |
| gcn/afgrl_seed2 | 88.67 | 88.40 | 87.50 | 136.7 |
| gcn/afgrl_seed3 | 88.57 | 89.07 | 88.01 | 136.2 |
| gcn/afgrl_seed4 | 88.04 | 88.58 | 87.20 | 136.5 |
| gcn/vicreg_seed0 | 89.23 | 89.51 | 87.85 | 136.4 |
| gcn/vicreg_seed1 | 88.97 | 89.50 | 87.69 | 134.3 |
| gcn/vicreg_seed2 | 89.24 | 89.24 | 87.54 | 134.6 |
| gcn/vicreg_seed3 | 89.27 | 89.56 | 87.66 | 134.3 |
| gcn/vicreg_seed4 | 89.40 | 89.67 | 87.78 | 133.6 |

Test accuracy (%) on AmazonComputers. A protocol fitted more than once reports the mean ± sample std over its random initialisations and, in brackets, the range.

- `graphssl`: GraphSSL: standardized features, L-BFGS to convergence, L2 on validation.
- `liblinear`: BGRL reference implementation: liblinear on L2-normalised rows, C on validation.
