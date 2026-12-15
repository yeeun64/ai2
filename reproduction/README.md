# Reproduce the numerical comparisons

Run `make replay` from the repository root. The CPU runner refits bounded cosine baselines with nested exhibition holdouts, reruns 9,999 conditional permutations, and compares observed and adjusted contrasts, p-values and denominators with the recorded results.

| Dataset | Meaning |
| --- | --- |
| `original_independent` | Horizontal candidate rows in the first independent sample |
| `2d_independent` | Reciprocal nearest-neighbour candidates in the first independent sample |
| `long` | Prospective horizontal rows, including the prespecified four-or-more-proposal comparison |
| `2d_long` | Prospective reciprocal nearest-neighbour candidates |

The datasets retain pair indices, group membership, pairwise numerical descriptors, cosine scores, proposal counts and the selected two-dimensional edges where applicable. Photo and exhibition IDs were replaced by numeric IDs within each dataset. Pair order, group order and measurement values were kept for deterministic replay. Null feature entries denote missing numerical measurements. Audit files contain expected aggregate comparisons and the directly associated multiplicity adjustment. [Public results and interpretation](../docs/research-method.md)
