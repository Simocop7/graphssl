| Embeddings | graphssl | liblinear | kNN | Rank |
|---|---|---|---|---|
| gcn/graphcl_seed0 | 92.25 | 92.63 | 92.47 | 110.3 |
| gcn/graphcl_seed1 | 92.61 | 92.94 | 92.16 | 108.6 |
| gcn/graphcl_seed2 | 93.04 | 93.27 | 92.14 | 111.7 |
| gcn/graphcl_seed3 | 92.22 | 93.06 | 92.39 | 113.2 |
| gcn/graphcl_seed4 | 92.61 | 93.19 | 92.27 | 111.1 |
| gcn/vicreg_seed0 | 92.48 | 92.91 | 92.71 | 126.1 |
| gcn/vicreg_seed1 | 92.60 | 93.04 | 92.53 | 125.1 |
| gcn/vicreg_seed2 | 92.73 | 92.83 | 92.48 | 126.6 |
| gcn/vicreg_seed3 | 92.81 | 93.02 | 92.43 | 129.1 |
| gcn/vicreg_seed4 | 92.63 | 92.96 | 92.63 | 125.3 |

Test accuracy (%) on AmazonPhoto. A protocol fitted more than once reports the mean ± sample std over its random initialisations and, in brackets, the range.

- `graphssl`: GraphSSL: standardized features, L-BFGS to convergence, L2 on validation.
- `liblinear`: BGRL reference implementation: liblinear on L2-normalised rows, C on validation.
