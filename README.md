# idop-rewire

**What changes when the same genes stay connected?**

Consider two simulated gene networks representing adjacent tissue and a tumor. In both, gene A points to C and D with a total outgoing weight of 4. The balance shifts from **3:1 to 1:3**. Gene B shifts in the opposite direction.

| Edge | Adjacent tissue | Tumor |
|:-----|----------------:|------:|
| A → C | 3 | 1 |
| A → D | 1 | 3 |
| B → C | 1 | 3 |
| B → D | 3 | 1 |
| E → F | 2 | 2 |

Every gene keeps the same number and total weight of incoming and outgoing edges. **What changes is how that weight is distributed among targets.**

`idop-rewire` compares two signed, directed networks. It measures the overall shift, ranks genes by their contribution, and traces each score back to individual edges.

## Try it

Save [network_score.py](network_score.py) next to your script and install NumPy and pandas:

```sh
python -m pip install numpy pandas
```

```python
import pandas as pd
from network_score import score_networks

edges = pd.DataFrame([
    ("A", "C", 3, 1),
    ("A", "D", 1, 3),
    ("B", "C", 1, 3),
    ("B", "D", 3, 1),
    ("E", "F", 2, 2),
], columns=["source", "target", "ref", "case"])

s = score_networks(edges, genes=list("ABCDEF"))
print(round(s.D, 3))  # 0.4
print(s.genes[["in", "out", "total"]])
print(s.edges[["source", "target", "delta", "share"]])
```

The network distance is **0.4**. The outgoing changes are split equally between A and B, and the incoming changes between C and D. Averaging the two perspectives gives **25% each** to A, B, C and D. E and F contribute zero.

## Use your own networks

Use the same genes and edge-weight definition in both networks. For qdODE networks, summarize contributions over the same expression index (EI) interval.

Supply the complete gene list, including isolates. Use one row per directed edge, with zero for an absent edge. Reverse edges go on separate rows. Each network needs at least one nonzero edge after self-loops are removed.

## Read the results

- **Network.** Divide each signed weight by its network's sum of absolute weights (`s.T_ref` or `s.T_case`). The distance `s.D` is half the sum of the absolute differences between normalized weights. It ranges from 0 to 1.
- **Genes.** In `s.genes`, `in` and `out` give each gene's percentage of incoming and outgoing change. Their average, `total`, determines the ranking.
- **Edges.** In `s.edges`, `delta` is the raw change (case minus reference), `delta_share` is the change after normalization, and `share` is the percentage of the overall difference.

The `D_part` column in either table sums to D. In the example, each of the four affected genes contributes 0.1. If the sum of absolute normalized differences is at most 1e-12, D is set to zero and genes are unranked.

Run the tests with `python -m unittest test_network_score.py`.

[MIT License](LICENSE) · Jiaqi Tang
