#!/usr/bin/env python3
"""
Fast DE annotation generator using scanpy rank_genes_groups.
Based on generate_annotations.py but optimized for large datasets.
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast DE annotations using scanpy")
    parser.add_argument("--input", required=True, help="Input .h5ad file path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--perturbation-col", default="perturbation", help="Column in adata.obs for perturbation identity")
    parser.add_argument("--control-pattern", default="^ctrl$|^NT$|^non-targeting$|^NegCtrl|^control$|^safe_harbor", help="Regex pattern to identify control cells")
    parser.add_argument("--obs-col", default=None, help="Optional: if observational, use this column as grouping")
    parser.add_argument("--control-group", default=None, help="When --obs-col is used, specify control group")
    parser.add_argument("--lfc-threshold", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-cells-per-perturbation", type=int, default=5)
    parser.add_argument("--report", default=None, help="Optional JSON path for summary")
    return parser.parse_args()


def identify_controls(adata: sc.AnnData, perturbation_col: str, control_pattern: str) -> pd.Series:
    import re
    pert = adata.obs[perturbation_col].astype(str)
    ctrl_mask = pert.str.contains(control_pattern, case=False, regex=True, na=False)
    literal_controls = {"ctrl", "control", "nt", "non-targeting", "negctrl", "neg_ctrl",
                        "safe_harbor", "scramble", "none", "unassigned"}
    ctrl_mask |= pert.str.lower().isin(literal_controls)
    return ctrl_mask


def run_de_scanpy(
    adata: sc.AnnData,
    group_col: str,
    group_name: str,
    ctrl_mask: pd.Series,
    lfc_threshold: float = 0.5,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Use scanpy rank_genes_groups for fast DE."""
    group_mask = adata.obs[group_col] == group_name
    if group_mask.sum() < 3 or ctrl_mask.sum() < 3:
        return pd.DataFrame()

    # Create a temporary subset with group labels
    subset = adata[group_mask | ctrl_mask].copy()
    subset.obs["_de_group"] = "ctrl"
    subset.obs.loc[group_mask[group_mask.index.isin(subset.obs_names)], "_de_group"] = "pert"

    # Use raw if available, else current X
    if "log1p" in subset.layers:
        subset.X = subset.layers["log1p"]

    try:
        sc.tl.rank_genes_groups(
            subset,
            groupby="_de_group",
            groups=["pert"],
            reference="ctrl",
            method="wilcoxon",
            corr_method="benjamini-hochberg",
            n_genes=subset.n_vars,
        )
    except Exception as e:
        print(f"  rank_genes_groups failed for {group_name}: {e}")
        return pd.DataFrame()

    result = subset.uns["rank_genes_groups"]
    gene_names = result["names"]["pert"]
    logfoldchanges = result["logfoldchanges"]["pert"]
    pvals = result["pvals"]["pert"]
    pvals_adj = result["pvals_adj"]["pert"]

    # Get mean expression
    pert_mean = np.asarray(subset[subset.obs["_de_group"] == "pert"].X.mean(axis=0)).flatten()
    ctrl_mean = np.asarray(subset[subset.obs["_de_group"] == "ctrl"].X.mean(axis=0)).flatten()

    df = pd.DataFrame({
        "gene": gene_names,
        "log2FC": logfoldchanges,
        "pval": pvals,
        "padj": pvals_adj,
        "mean_pert": pert_mean,
        "mean_ctrl": ctrl_mean,
    })
    df["label"] = ((df["padj"] < alpha) & (df["log2FC"].abs() > lfc_threshold)).astype(int)
    df["direction"] = np.where(df["log2FC"] > 0, 1, -1)
    df["direction"] = np.where(df["label"] == 0, 0, df["direction"])
    return df


def zero_shot_gene_split(df: pd.DataFrame, test_ratio: float = 0.2, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    all_genes = set(df["pert"].unique()) | set(df["gene"].unique())
    all_genes = sorted(all_genes)
    n_test = max(1, int(len(all_genes) * test_ratio))
    test_genes = set(rng.choice(all_genes, n_test, replace=False))
    train_genes = set(all_genes) - test_genes

    def assign_split(row):
        if row["pert"] in test_genes or row["gene"] in test_genes:
            return "test_gene"
        return "train"

    df["split"] = df.apply(assign_split, axis=1)
    return df, train_genes, test_genes


def generate_annotations(args: argparse.Namespace) -> pd.DataFrame:
    print(f"[Annotation] Loading {args.input}")
    adata = sc.read_h5ad(args.input)

    group_col = args.obs_col if args.obs_col else args.perturbation_col
    print(f"[Annotation] Using group column: {group_col}")

    if args.obs_col and args.control_group:
        ctrl_mask = adata.obs[group_col].astype(str) == args.control_group
    else:
        ctrl_mask = identify_controls(adata, group_col, args.control_pattern)

    n_ctrl = ctrl_mask.sum()
    print(f"[Annotation] Control cells: {n_ctrl} / {adata.n_obs}")
    if n_ctrl == 0:
        print("[Annotation] WARNING: No control cells found! Using rarest group as fallback.")
        pert_counts = adata.obs[group_col].value_counts()
        rare_pert = pert_counts.idxmin()
        ctrl_mask = adata.obs[group_col] == rare_pert
        print(f"[Annotation] Fallback control: '{rare_pert}' ({ctrl_mask.sum()} cells)")

    all_perts = adata.obs[group_col].astype(str).unique()
    target_perts = []
    skip_set = {"ctrl", "control", "nt", "non-targeting", "negctrl", "safe_harbor", "none", "unassigned"}
    # Also exclude any group that was identified as control by the control pattern
    ctrl_perts = set(adata.obs.loc[ctrl_mask, group_col].astype(str).unique())
    for p in all_perts:
        if p.lower() in skip_set or p in ctrl_perts:
            continue
        n_cells = (adata.obs[group_col] == p).sum()
        if n_cells >= args.min_cells_per_perturbation:
            target_perts.append(p)

    print(f"[Annotation] Perturbations to test: {len(target_perts)}")

    results = []
    for pert in sorted(target_perts):
        print(f"  Testing {pert} ({(adata.obs[group_col] == pert).sum()} cells) ...")
        de_df = run_de_scanpy(
            adata, group_col, pert, ctrl_mask,
            lfc_threshold=args.lfc_threshold, alpha=args.alpha
        )
        if de_df.empty:
            continue
        de_df["pert"] = pert
        results.append(de_df)

    if not results:
        print("[Annotation] ERROR: No DE results generated.")
        sys.exit(1)

    full_df = pd.concat(results, ignore_index=True)
    full_df = full_df[["pert", "gene", "label", "direction", "log2FC", "pval", "padj", "mean_pert", "mean_ctrl"]]

    print(f"[Annotation] Running zero-shot gene split (test_ratio={args.test_ratio}, seed={args.seed})")
    full_df, train_genes, test_genes = zero_shot_gene_split(full_df, args.test_ratio, args.seed)

    n_train = (full_df["split"] == "train").sum()
    n_test = (full_df["split"] == "test_gene").sum()
    n_pos = full_df["label"].sum()
    print(f"[Annotation] Total pairs: {len(full_df)}")
    print(f"[Annotation] Train: {n_train} | Test: {n_test}")
    print(f"[Annotation] Positive labels: {n_pos} ({n_pos/len(full_df)*100:.2f}%)")
    print(f"[Annotation] Held-out genes: {len(test_genes)} / {len(train_genes | test_genes)}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(out_path, index=False)
    print(f"[Annotation] Saved to {out_path}")

    if args.report:
        report = {
            "input": args.input,
            "output": args.output,
            "n_cells_total": int(adata.n_obs),
            "n_genes_total": int(adata.n_vars),
            "n_controls": int(n_ctrl),
            "n_perturbations": len(target_perts),
            "n_pairs": int(len(full_df)),
            "n_train": int(n_train),
            "n_test": int(n_test),
            "n_positive": int(n_pos),
            "positive_rate": round(float(n_pos / len(full_df)), 4),
            "n_train_genes": len(train_genes),
            "n_test_genes": len(test_genes),
            "test_ratio": args.test_ratio,
            "seed": args.seed,
            "lfc_threshold": args.lfc_threshold,
            "alpha": args.alpha,
            "perturbations_tested": sorted(target_perts),
        }
        with open(args.report, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[Annotation] Report saved to {args.report}")

    return full_df


if __name__ == "__main__":
    args = parse_args()
    generate_annotations(args)
