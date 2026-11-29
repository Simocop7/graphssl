| Embeddings | graphssl | liblinear | kNN | Rank |
|---|---|---|---|---|
| gcn/dgi_seed0 | 91.42 | 91.95 | 90.45 | 167.9 |
| gcn/dgi_seed1 | 91.87 | 92.28 | 91.14 | 165.9 |
| gcn/dgi_seed2 | 91.53 | 92.29 | 90.83 | 166.7 |
| gcn/dgi_seed3 | 91.74 | 92.37 | 91.05 | 166.8 |
| gcn/dgi_seed4 | 91.57 | 92.13 | 90.91 | 170.1 |

Test accuracy (%) on CoauthorCS. A protocol fitted more than once reports the mean ± sample std over its random initialisations and, in brackets, the range.

- `graphssl`: GraphSSL: standardized features, L-BFGS to convergence, L2 on validation.
- `liblinear`: BGRL reference implementation: liblinear on L2-normalised rows, C on validation.
