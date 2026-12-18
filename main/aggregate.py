"""
aggregate.py — Phase 5: per-dataset normalization + ranking, aggregated across
datasets (overall + per ADMET category). Deterministic; runs in seconds.

Reads metrics_long.parquet (+ kmeans_degeneracy.parquet) and writes:

  aggregated_per_dataset.parquet   substrate grain (one row per
                                   dataset x probe x metric x sweep x source):
                                   raw point+CI, floor, skill-score norm + carried
                                   CIs, normalized_gap, per-slice rank, flags.
                                   This is the dataset x source rank matrix Phase 6
                                   pivots for Friedman/Nemenyi.
  aggregated.parquet               aggregate grain (one row per
                                   scope x metric_basis x probe x sweep_selector x
                                   source): average_rank + normalized_gap (+ sd),
                                   overall and per-category.
  aggregate_qa.json                source-completeness, flags, chosen headline k,
                                   per-k acceptability table, category n's.

LOCKED DESIGN (user sign-off F5.1–F5.7):
  * Normalization = SKILL SCORE with FIXED anchors: norm = (x - floor)/(perfect -
    floor), floor = RANDOM chance (per dataset/metric), perfect = theoretical best
    (1.0 if higher_is_better else 0.0). One formula, both directions (perfect<floor
    for lower-is-better flips the sign correctly). CI-carry is therefore an exact
    affine map of (ci_lo, ci_hi). Below-floor values are kept (negative), not
    clipped. perfect==floor => degenerate => norm NaN, flagged, excluded from gap
    aggregation but ranks still computed.                                   [F5.1/5.7]
  * normalized_gap = 1 - norm_score (distance-to-perfect, chance-anchored).  [F5.2]
  * Average-rank = per-(dataset,probe,metric,sweep) rank across the embedding
    sources (1=best, average ties), aggregated as the mean over the scope. RANDOM is
    the floor anchor only, never ranked.                                     [F5.2]
  * Headline operating point per probe (the cross-probe comparison feeding Phase 6):
    kNN/Ridge=full; MLP=full train (uniform full-supervision); k-means=a single fixed
    k auto-selected from the degeneracy diagnostic (label-free), with best-over-k
    carried ONLY as an explicitly labelled oracle upper-envelope.            [F5.3]
  * Scopes: metric_basis="primary" (clf AUROC / reg MAE — cross-task headline) plus
    each individual metric (within-task); overall + 6 ADMET categories; n_datasets on
    every row; small categories flagged underpowered.                        [F5.4]
  * Aggregate-level CIs are NOT fabricated here — they require resampling and belong
    to Phase 6. Phase 5 carries per-dataset CIs forward only.                 [F5.6]

Run:
    python aggregate.py --metrics metrics_long.parquet
    python aggregate.py --metrics metrics_long.parquet --headline_k 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import config

# Headline-k auto-selection rule (label-free; documented + overridable). A dataset is
# "acceptable" at k if it never empties a cluster and its median under-filled fraction
# stays <= MAX_UNDERFILLED; the headline k is the LARGEST k with >= MIN_ACCEPT_DATASETS
# acceptable. Reported in aggregate_qa.json so the choice is transparent.       [F5.3]
HEADLINE_K_MAX_UNDERFILLED = 0.25
HEADLINE_K_MIN_ACCEPT_DATASETS = 0.90

SMALL_CATEGORY_MIN = 3   # categories with fewer datasets flagged underpowered  [F5.4]


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────

def perfect_value(metric: str) -> float:
    """Theoretical best of a metric: 1.0 for higher-is-better (auroc/auprc/spearman/
    pearson/r2), 0.0 for lower-is-better (mae/rmse). Derived from the direction
    registry so there is no second source of truth."""
    if metric not in config.METRIC_HIGHER_IS_BETTER:
        raise KeyError(f"metric {metric!r} missing from METRIC_HIGHER_IS_BETTER")
    return 1.0 if config.METRIC_HIGHER_IS_BETTER[metric] else 0.0


def source_kind(source: str) -> str:
    return "ecfp" if source == config.ECFP_KEY else "neural"


def _rank_slice(points: np.ndarray, higher_is_better: bool) -> np.ndarray:
    """1=best, average ties, over the FINITE points only; NaN points (undefined
    metric, e.g. Spearman on a constant k-means readout) get a NaN rank rather than
    poisoning the whole slice. Uses raw points (no floor)."""
    points = np.asarray(points, dtype=float)
    out = np.full(points.shape, np.nan)
    fin = np.isfinite(points)
    if fin.any():
        oriented = points[fin] if higher_is_better else -points[fin]
        out[fin] = rankdata(-oriented, method="average")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# substrate: normalize + rank per (dataset, probe, metric, sweep)
# ──────────────────────────────────────────────────────────────────────────────

def build_substrate(df: pd.DataFrame) -> pd.DataFrame:
    emb = df[~df["is_floor"]].copy()
    floors = df[df["is_floor"]]

    floor_map = {(d, m): p for d, m, p in
                 zip(floors["dataset"], floors["metric"], floors["point"])}

    # attach floor + perfect
    keys = list(zip(emb["dataset"], emb["metric"]))
    missing = sorted({k for k in keys if k not in floor_map})
    if missing:
        raise RuntimeError(f"missing RANDOM floor for (dataset,metric): {missing[:10]}")
    emb["floor"] = [floor_map[k] for k in keys]
    emb["perfect"] = emb["metric"].map(perfect_value).astype(float)

    denom = emb["perfect"].to_numpy() - emb["floor"].to_numpy()
    degenerate = denom == 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        emb["norm_score"] = np.where(degenerate, np.nan,
                                     (emb["point"].to_numpy() - emb["floor"].to_numpy()) / denom)
        a = (emb["ci_lo"].to_numpy() - emb["floor"].to_numpy()) / denom
        b = (emb["ci_hi"].to_numpy() - emb["floor"].to_numpy()) / denom
    a = np.where(degenerate, np.nan, a)
    b = np.where(degenerate, np.nan, b)
    emb["norm_ci_lo"] = np.minimum(a, b)        # affine map may invert order (lower-is-better)
    emb["norm_ci_hi"] = np.maximum(a, b)
    emb["normalized_gap"] = 1.0 - emb["norm_score"]
    emb["gap_ci_lo"] = 1.0 - emb["norm_ci_hi"]
    emb["gap_ci_hi"] = 1.0 - emb["norm_ci_lo"]
    emb["norm_degenerate"] = degenerate
    emb["below_floor"] = (~degenerate) & (emb["norm_score"].to_numpy() < 0.0)
    emb["source_kind"] = emb["source"].map(source_kind)

    # integrity: identical source set across datasets within each (probe,metric,sweep)
    for (probe, metric, swt), g in emb.groupby(["probe", "metric", "sweep_token"], sort=False):
        srcsets = g.groupby("dataset")["source"].agg(frozenset)
        if srcsets.nunique() != 1:
            raise RuntimeError(
                f"source set differs across datasets in slice probe={probe} metric={metric} "
                f"sweep={swt}: {sorted({len(x) for x in set(srcsets)})} distinct sizes — ranks not comparable")

    gkeys = ["probe", "metric", "sweep_token", "dataset"]

    def _rg(g):
        return pd.Series(_rank_slice(g["point"].to_numpy(), bool(g["higher_is_better"].iloc[0])),
                         index=g.index)

    emb["rank"] = emb.groupby(gkeys, sort=False, group_keys=False).apply(_rg)
    emb["n_sources"] = emb.groupby(gkeys)["point"].transform(lambda s: int(np.isfinite(s).sum()))
    return emb


# ──────────────────────────────────────────────────────────────────────────────
# headline-k selection (from kmeans degeneracy diagnostic)
# ──────────────────────────────────────────────────────────────────────────────

def pick_headline_k(deg: pd.DataFrame, override):
    table = []
    if deg is None or deg.empty:
        return (override if override is not None else None), table
    ks = [k for k in config.K_SWEEP_PRIMARY if k in set(deg["k"])]
    for k in ks:
        dk = deg[deg["k"] == k]
        per_ds = dk.groupby("dataset").agg(
            empties=("n_empty_clusters", lambda s: bool((s > 0).any())),
            med_underfilled=("underfilled_cluster_fraction", "median"))
        acceptable = (~per_ds["empties"]) & (per_ds["med_underfilled"] <= HEADLINE_K_MAX_UNDERFILLED)
        frac = float(acceptable.mean())
        table.append(dict(k=int(k), acceptable_fraction=frac, n_datasets=int(len(per_ds))))
    if override is not None:
        return int(override), table
    ok = [t["k"] for t in table if t["acceptable_fraction"] >= HEADLINE_K_MIN_ACCEPT_DATASETS]
    if ok:
        return max(ok), table
    return (min(ks) if ks else None), table   # fallback: smallest k (flagged in QA)


def headline_sweep_token(probe: str, task: str, headline_k):
    if probe in ("knn", "ridge"):
        return "full"
    if probe == "mlp":
        return "full"
    if probe == "kmeans":
        return None if headline_k is None else f"k{int(headline_k)}"
    raise ValueError(probe)


# ──────────────────────────────────────────────────────────────────────────────
# aggregation
# ──────────────────────────────────────────────────────────────────────────────

def _agg_block(sub: pd.DataFrame, idcols: dict) -> list:
    """Aggregate a per-dataset (one row per dataset x source) block over datasets,
    producing overall + per-category rows."""
    rows = []

    def emit(scope, category, g):
        for source, gs in g.groupby("source", sort=True):
            rank = gs["rank"].to_numpy()
            fr = np.isfinite(rank)
            ns = gs["norm_score"].to_numpy()
            gap = gs["normalized_gap"].to_numpy()
            rows.append(dict(
                **idcols, scope=scope, category=category, source=source,
                source_kind=source_kind(source),
                n_datasets=int(gs["dataset"].nunique()),
                n_datasets_ranked=int(fr.sum()),
                n_datasets_norm=int(np.isfinite(ns).sum()),
                average_rank=float(np.nanmean(rank)) if fr.any() else np.nan,
                sd_rank=float(np.nanstd(rank, ddof=1)) if fr.sum() > 1 else (0.0 if fr.sum() == 1 else np.nan),
                rank_min=float(np.nanmin(rank)) if fr.any() else np.nan,
                rank_max=float(np.nanmax(rank)) if fr.any() else np.nan,
                mean_norm_score=float(np.nanmean(ns)) if np.isfinite(ns).any() else np.nan,
                sd_norm_score=float(np.nanstd(ns, ddof=1)) if np.isfinite(ns).sum() > 1 else np.nan,
                mean_normalized_gap=float(np.nanmean(gap)) if np.isfinite(gap).any() else np.nan,
                sd_normalized_gap=float(np.nanstd(gap, ddof=1)) if np.isfinite(gap).sum() > 1 else np.nan,
            ))

    emit("overall", "ALL", sub)
    for cat, gc in sub.groupby("category", sort=True):
        emit("category", cat, gc)
    return rows


def primary_subset(emb: pd.DataFrame) -> pd.DataFrame:
    """One metric per dataset: its task's primary metric (clf AUROC / reg MAE)."""
    prim = emb["task_type"].map(config.PRIMARY_METRIC)
    return emb[emb["metric"] == prim]


def build_aggregates(emb: pd.DataFrame, headline_k):
    out = []

    # ---- (A) specific-metric, per-sweep  (curves; within-task) ----
    for metric, gm in emb.groupby("metric", sort=True):
        tier = gm["metric_tier"].iloc[0]
        for swt, gs in gm.groupby("sweep_token", sort=True):
            idc = dict(metric_basis=metric, metric_tier=tier, probe=gs["probe"].iloc[0],
                       sweep_selector=swt, is_headline=False, kmeans_k_selection="NA")
            # probe is fixed within (metric, sweep_token)? sweep_token encodes probe family,
            # but knn/ridge share "full"; split by probe explicitly:
            for probe, gp in gs.groupby("probe", sort=True):
                idc2 = {**idc, "probe": probe}
                out += _agg_block(gp, idc2)

    # ---- (B) headline collapse: specific metric + primary ----
    def headline_rows(block: pd.DataFrame, metric_basis: str, tier: str):
        rows = []
        for probe, gp in block.groupby("probe", sort=True):
            task_of = gp["task_type"]
            want = [headline_sweep_token(probe, t, headline_k) for t in task_of]
            sel = gp[gp["sweep_token"].to_numpy() == np.array(want)]
            if sel.empty:
                continue
            idc = dict(metric_basis=metric_basis, metric_tier=tier, probe=probe,
                       sweep_selector="headline", is_headline=True, kmeans_k_selection="NA")
            rows += _agg_block(sel, idc)
        return rows

    for metric, gm in emb.groupby("metric", sort=True):
        out += headline_rows(gm, metric, gm["metric_tier"].iloc[0])
    out += headline_rows(primary_subset(emb), "primary", "primary")

    # ---- (C) k-means oracle best-over-k (explicitly labelled upper envelope) ----
    def oracle_rows(block: pd.DataFrame, metric_basis: str, tier: str):
        km = block[block["probe"] == "kmeans"]
        if km.empty:
            return []
        # best k per (dataset, source) by oriented point (idxmax = first max, deterministic).
        # Non-finite points (undefined metric at some k) are excluded via -inf so they are
        # never selected; if ALL k are non-finite the first is kept (its NaN propagates).
        oriented = np.where(km["higher_is_better"].to_numpy(),
                            km["point"].to_numpy(), -km["point"].to_numpy())
        oriented = np.where(np.isfinite(oriented), oriented, -np.inf)
        idx = km.assign(_o=oriented).groupby(["dataset", "source"], sort=False)["_o"].idxmax()
        best = km.loc[idx].copy()
        # re-rank across sources within each dataset (sources now at differing k)
        for ds, gg in best.groupby("dataset"):
            best.loc[gg.index, "rank"] = _rank_slice(gg["point"].to_numpy(),
                                                     bool(gg["higher_is_better"].iloc[0]))
        idc = dict(metric_basis=metric_basis, metric_tier=tier, probe="kmeans",
                   sweep_selector="oracle_best_k", is_headline=False,
                   kmeans_k_selection="oracle_best")
        return _agg_block(best, idc)

    for metric, gm in emb.groupby("metric", sort=True):
        out += oracle_rows(gm, metric, gm["metric_tier"].iloc[0])
    out += oracle_rows(primary_subset(emb), "primary", "primary")

    return pd.DataFrame(out)


# ──────────────────────────────────────────────────────────────────────────────
# driver
# ──────────────────────────────────────────────────────────────────────────────

def run(metrics_path, out_agg, out_sub, headline_k_override):
    metrics_path = Path(metrics_path)
    df = pd.read_parquet(metrics_path)
    deg_path = metrics_path.parent / "kmeans_degeneracy.parquet"
    deg = pd.read_parquet(deg_path) if deg_path.exists() else None

    emb = build_substrate(df)
    headline_k, k_table = pick_headline_k(deg, headline_k_override)
    headline_fallback = bool(deg is not None and not deg.empty and headline_k is not None and
                             not any(t["k"] == headline_k and
                                     t["acceptable_fraction"] >= HEADLINE_K_MIN_ACCEPT_DATASETS
                                     for t in k_table) and headline_k_override is None)

    # mark is_headline on the substrate (per row, by the row's task)
    want = [headline_sweep_token(p, t, headline_k)
            for p, t in zip(emb["probe"], emb["task_type"])]
    emb["is_headline"] = emb["sweep_token"].to_numpy() == np.array(want)

    agg = build_aggregates(emb, headline_k)

    # ---- write substrate ----
    sub_cols = ["dataset", "category", "probe", "task_type", "metric", "metric_tier",
                "sweep_token", "sweep_value_int", "source", "source_kind",
                "point", "ci_lo", "ci_hi", "floor", "perfect",
                "norm_score", "norm_ci_lo", "norm_ci_hi",
                "normalized_gap", "gap_ci_lo", "gap_ci_hi",
                "rank", "n_sources", "below_floor", "norm_degenerate", "is_headline"]
    sub = emb[sub_cols].copy()
    sub["sweep_value_int"] = sub["sweep_value_int"].astype("Int64")
    sub = sub.sort_values(["dataset", "probe", "metric", "sweep_token", "source"],
                          kind="stable").reset_index(drop=True)
    sub.to_parquet(out_sub, index=False)

    # ---- write aggregate ----
    agg["n_datasets"] = agg["n_datasets"].astype("Int64")
    agg["n_datasets_norm"] = agg["n_datasets_norm"].astype("Int64")
    agg = agg.sort_values(["metric_basis", "probe", "sweep_selector", "scope",
                           "category", "source"], kind="stable").reset_index(drop=True)
    agg["small_category"] = (agg["scope"] == "category") & (agg["n_datasets"] < SMALL_CATEGORY_MIN)
    agg.to_parquet(out_agg, index=False)

    # ---- QA ----
    cat_counts = {c: int((emb.drop_duplicates("dataset")["category"] == c).sum())
                  for c in config.ADMET_CATEGORY_ORDER}
    qa = dict(
        n_metrics_long_rows=int(len(df)), n_substrate_rows=int(len(sub)),
        n_aggregate_rows=int(len(agg)),
        n_embedding_sources=int(emb["source"].nunique()),
        expected_embedding_sources=len(config.EMBEDDING_SOURCES),
        source_count_matches_expected=bool(emb["source"].nunique() == len(config.EMBEDDING_SOURCES)),
        headline_k=headline_k, headline_k_override=headline_k_override,
        headline_k_fallback_no_clean_k=headline_fallback,
        headline_k_acceptability_table=k_table,
        n_below_floor=int(emb["below_floor"].sum()),
        n_norm_degenerate=int(emb["norm_degenerate"].sum()),
        category_n_datasets=cat_counts,
        unknown_category_datasets=sorted(emb.loc[emb["category"] == "Unknown", "dataset"].unique().tolist()),
        small_categories=[c for c, n in cat_counts.items() if 0 < n < SMALL_CATEGORY_MIN],
    )
    with open(Path(out_agg).parent / "aggregate_qa.json", "w") as f:
        json.dump(qa, f, indent=2, default=str)

    print(f"[aggregate] substrate_rows={len(sub)} aggregate_rows={len(agg)} "
          f"sources={emb['source'].nunique()}/{len(config.EMBEDDING_SOURCES)} "
          f"headline_k={headline_k}{' (FALLBACK)' if headline_fallback else ''} "
          f"below_floor={qa['n_below_floor']} degenerate={qa['n_norm_degenerate']}")
    print(f"[aggregate] wrote {out_agg}, {out_sub}, aggregate_qa.json")
    if qa["unknown_category_datasets"]:
        print(f"[aggregate] WARNING unknown-category datasets: {qa['unknown_category_datasets']}")
    return agg, sub


def main():
    p = argparse.ArgumentParser(description="Phase 5: aggregation (rank + skill-score gap).")
    p.add_argument("--metrics", default=str(config.METRICS_LONG_PATH))
    p.add_argument("--out", default=str(config.AGGREGATED_PATH))
    p.add_argument("--out_per_dataset", default="aggregated_per_dataset.parquet")
    p.add_argument("--headline_k", type=int, default=None,
                   help="Override the auto-selected fixed k for the k-means headline.")
    args = p.parse_args()
    run(args.metrics, args.out, args.out_per_dataset, args.headline_k)


if __name__ == "__main__":
    main()