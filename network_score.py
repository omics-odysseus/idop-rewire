"""Attribute the distance between two signed, directed networks to genes and edges."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class NetworkScore:
    D: float
    T_ref: float
    T_case: float
    genes: pd.DataFrame
    edges: pd.DataFrame


def score_networks(edges, genes):
    """One row per directed pair: source, target, ref, case. Keep isolates in genes.

    D is total variation over (source, target, sign). Shares are percentages;
    D_part is the corresponding contribution in distance units.
    """
    names = pd.Index(genes, name="gene")
    if not names.is_unique or names.hasnans or any(isinstance(x, str) and not x.strip() for x in names):
        raise ValueError("Supply unique, nonempty gene names.")
    required = ["source", "target", "ref", "case"]
    if not edges.columns.is_unique or not set(required).issubset(edges.columns):
        raise ValueError("Provide source, target, ref and case once each.")
    src = names.get_indexer(edges["source"])
    dst = names.get_indexer(edges["target"])
    if (src < 0).any() or (dst < 0).any():
        raise ValueError("Every source and target must be present in genes.")
    keep = src != dst
    src, dst = src[keep], dst[keep]
    # Ordered pair IDs distinguish i -> j from j -> i without an n-by-n matrix.
    if pd.Index(src * len(names) + dst).has_duplicates:
        raise ValueError("Duplicate directed edge: use a single row for each source-target pair.")

    ref = edges["ref"].to_numpy(dtype=float, na_value=np.nan)[keep]
    case = edges["case"].to_numpy(dtype=float, na_value=np.nan)[keep]
    if not (np.isfinite(ref).all() and np.isfinite(case).all()):
        raise ValueError("Weights must be finite. Use 0 for an absent edge, not for missing data.")
    t0, t1 = float(np.abs(ref).sum()), float(np.abs(case).sum())
    for label, mass in (("ref", t0), ("case", t1)):
        if not 0 < mass < np.inf:
            raise ValueError(f"{label}: D is undefined without positive finite non-self weight mass.")

    p, q = ref / t0, case / t1
    delta = case - ref
    shift = q - p
    gap = np.abs(shift)
    l1 = float(gap.sum())
    if l1 <= 1e-12:
        distance, share = 0., np.zeros_like(gap)
    else:
        distance = min(l1 / 2, 1.)
        share = 100 * gap / l1

    raw = np.abs(delta)

    def sums(ids, values):
        return np.bincount(ids, weights=values, minlength=len(names))

    incoming, outgoing = sums(dst, share), sums(src, share)
    total = (incoming + outgoing) / 2
    g = pd.DataFrame({"in": incoming, "raw_in": sums(dst, raw),
                      "out": outgoing, "raw_out": sums(src, raw), "total": total}, index=names)
    g["rank"] = g.total.where(g.total > 0).rank(ascending=False, method="min").astype("Int64")
    g["D_part"] = distance * total / 100
    e = pd.DataFrame({
        "source": names.take(src), "target": names.take(dst), "ref": ref, "case": case,
        "ref_share": p, "case_share": q, "raw": raw, "share": share,
        "delta": delta, "delta_share": shift, "D_part": distance * share / 100,
    }, index=edges.index[keep])
    return NetworkScore(distance, t0, t1, g.sort_values("total", ascending=False, kind="stable"),
                        e.sort_values("share", ascending=False, kind="stable"))
