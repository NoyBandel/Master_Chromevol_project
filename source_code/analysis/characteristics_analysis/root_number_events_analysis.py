#!/usr/bin/env python3
"""Explore ChromEvol M0 root chromosome number and its association with M0 expected events.

Run from the project root:
    python -m source_code.analysis.characteristics_analysis.root_number_events_analysis --run exploratory
    python -m source_code.analysis.characteristics_analysis.root_number_events_analysis --run correlations
    python -m source_code.analysis.characteristics_analysis.root_number_events_analysis --run all

Inputs are the integrated baseline family feature matrix, the original 95-family
list, and transition-specific family lists. No ChromEvol reruns are required.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, t as student_t

from source_code import constants as core

TRANSITIONS = ("dupl", "gain", "loss")
NAMES = {"dupl": "Duplication", "gain": "Gain", "loss": "Loss"}
FILTER_TAG = "range25_events15_size50"
DEFAULT_MATRIX = core.ANALYSIS_DIR / "integrated_model_features" / "baseline" / "family_feature_matrix.csv"
DEFAULT_ORIGINAL = core.INPUT_DATA_DIR / "families_for_analysis.txt"
DEFAULT_FILTERED = core.INPUT_DATA_DIR / "filtered_families" / FILTER_TAG
DEFAULT_OUTPUT = core.ANALYSIS_DIR / "characteristics_analysis" / "root_number_events"
LOGGER = logging.getLogger("root_number_events")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", choices=("exploratory", "correlations", "all"), default="all")
    p.add_argument("--matrix-file", type=Path, default=DEFAULT_MATRIX)
    p.add_argument("--original-families-file", type=Path, default=DEFAULT_ORIGINAL)
    p.add_argument("--filtered-families-dir", type=Path, default=DEFAULT_FILTERED)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--exclude-filtered-family", default="meliaceae", help="Explicit exclusion from filtered subsets only")
    p.add_argument("--bootstrap", type=int, default=2000, help="Number of family-level bootstrap replicates for correlation CIs")
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def read_family_list(path: Path) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Family list not found: {path}")
    lines = [x.strip().lower() for x in path.read_text(encoding="utf-8-sig").splitlines()]
    values = [x for x in lines if x and not x.startswith("#")]
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicated family names in {path}")
    return set(values)


def load_data(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, set[str]]]:
    if not args.matrix_file.is_file():
        raise FileNotFoundError(f"Feature matrix missing: {args.matrix_file}")
    matrix = pd.read_csv(args.matrix_file)
    columns = ["family_name", "family_size", *[f"{tr}_root_chrom_num" for tr in TRANSITIONS],
               *[f"{tr}_tested_transition_num_of_events" for tr in TRANSITIONS]]
    missing = sorted(set(columns) - set(matrix.columns))
    if missing:
        raise ValueError(f"Missing feature matrix columns: {missing}")
    matrix["family_name"] = matrix["family_name"].astype("string").str.strip().str.lower()
    if matrix["family_name"].isna().any() or matrix["family_name"].duplicated().any():
        raise ValueError("Family matrix contains missing or duplicate family names")
    original = read_family_list(args.original_families_file)
    available = set(matrix["family_name"])
    if original - available:
        raise ValueError(f"Missing original families from matrix: {sorted(original - available)}")
    if len(original) != 95:
        LOGGER.warning("Expected 95 original families; list contains %s", len(original))
    matrix = matrix[matrix["family_name"].isin(original)].copy().sort_values("family_name")
    for c in columns[1:]:
        matrix[c] = pd.to_numeric(matrix[c], errors="coerce")
    for c in columns[1:]:
        if not np.isfinite(matrix[c].to_numpy(float)).all():
            bad = matrix.loc[~np.isfinite(matrix[c].to_numpy(float)), "family_name"].tolist()
            raise ValueError(f"Invalid/missing {c} for families: {bad}")
    if (matrix["family_size"] <= 0).any():
        raise ValueError("Family sizes must be positive")
    for tr in TRANSITIONS:
        if (matrix[f"{tr}_root_chrom_num"] <= 0).any():
            raise ValueError(f"Nonpositive root numbers for {tr}")
        if (matrix[f"{tr}_tested_transition_num_of_events"] < 0).any():
            raise ValueError(f"Negative expected events for {tr}")
    root = matrix["gain_root_chrom_num"].to_numpy(float)
    for tr in ("dupl", "loss"):
        other = matrix[f"{tr}_root_chrom_num"].to_numpy(float)
        if not np.allclose(root, other, atol=1e-8, rtol=0):
            mismatch = matrix.loc[~np.isclose(root, other, atol=1e-8, rtol=0), "family_name"].tolist()
            raise ValueError(f"Root M0 estimates disagree across transitions ({tr}): {mismatch}")
    matrix["root_number"] = root
    filtered = {}
    for tr in TRANSITIONS:
        families = read_family_list(args.filtered_families_dir / f"{tr}_families.txt")
        if families - original:
            raise ValueError(f"{tr} filtered list contains families not in original list: {sorted(families - original)}")
        excluded = args.exclude_filtered_family.strip().lower()
        if excluded and excluded in families:
            LOGGER.info("Explicitly excluding %s from %s filtered sample", excluded, tr)
            families.remove(excluded)
        filtered[tr] = families
        LOGGER.info("%s: %d filtered families", tr, len(families))
    long_parts = []
    for tr in TRANSITIONS:
        block = matrix[["family_name", "family_size", "root_number", f"{tr}_tested_transition_num_of_events"]].copy()
        block = block.rename(columns={f"{tr}_tested_transition_num_of_events": "expected_events"})
        block["transition"] = tr
        block["in_filtered_sample"] = block["family_name"].isin(filtered[tr])
        long_parts.append(block)
    long_data = pd.concat(long_parts, ignore_index=True)
    long_data = long_data[["family_name", "transition", "root_number", "expected_events", "family_size", "in_filtered_sample"]]
    return matrix, long_data, filtered


def descriptive(series: pd.Series) -> dict:
    s = pd.to_numeric(series, errors="coerce").dropna()
    return dict(n=int(s.size), mean=float(s.mean()), median=float(s.median()), sd=float(s.std(ddof=1)),
                minimum=float(s.min()), q1=float(s.quantile(.25)), q3=float(s.quantile(.75)),
                iqr=float(s.quantile(.75) - s.quantile(.25)), maximum=float(s.max()),
                n_unique=int(s.nunique()))


def exploratory(matrix: pd.DataFrame, long_data: pd.DataFrame, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    groups = [("original", matrix["root_number"])]
    for tr in TRANSITIONS:
        data = long_data[(long_data.transition == tr) & long_data.in_filtered_sample]
        groups.append((f"filtered_{tr}", data["root_number"]))
    summaries = pd.DataFrame([{"sample": name, **descriptive(s)} for name, s in groups])
    f_summary = out / "root_number_summary.csv"
    summaries.to_csv(f_summary, index=False)
    counts = matrix.groupby("root_number", as_index=False).size().rename(columns={"size": "n_families"})
    f_counts = out / "root_number_frequencies.csv"
    counts.to_csv(f_counts, index=False)
    f_families = out / "root_number_families.csv"
    matrix[["family_name", "root_number", "family_size"]].to_csv(f_families, index=False)
    f_extremes = out / "root_number_extremes.csv"
    pd.concat([matrix.nsmallest(10, "root_number").assign(extreme="lowest"),
               matrix.nlargest(10, "root_number").assign(extreme="highest")])[
                   ["extreme", "family_name", "root_number", "family_size"]].to_csv(f_extremes, index=False)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    vals = matrix["root_number"].to_numpy(float)
    edges = np.arange(np.floor(vals.min()) - .5, np.ceil(vals.max()) + 1.5, 1)
    ax.hist(vals, bins=edges, color="0.6", edgecolor="white")
    ax.axvline(np.median(vals), color="black", ls="--", lw=1.5, label=f"Median = {np.median(vals):g}")
    ax.axvline(np.mean(vals), color="0.35", ls=":", lw=1.8, label=f"Mean = {np.mean(vals):.1f}")
    ax.set(xlabel="Inferred root chromosome number (M0)", ylabel="Number of families",
           title=f"Root chromosome number across original families (n={len(vals)})")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig_hist = out / "root_number_distribution.png"
    fig.savefig(fig_hist, dpi=300)
    fig.savefig(out / "root_number_distribution.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    arrays = [s.to_numpy(float) for _, s in groups]
    labels = [f"Original\n(n={len(arrays[0])})"] + [f"{NAMES[tr]} filtered\n(n={len(arrays[i+1])})" for i, tr in enumerate(TRANSITIONS)]
    ax.boxplot(arrays, tick_labels=labels, patch_artist=True,
               boxprops={"facecolor": "0.85", "edgecolor": "0.3"}, medianprops={"color": "black", "linewidth": 1.6})
    rng = np.random.default_rng(2026)
    for i, values in enumerate(arrays, start=1):
        ax.scatter(i + rng.uniform(-.12, .12, len(values)), values, s=17, alpha=.52, color="0.25", zorder=3)
    ax.set(ylabel="Inferred root chromosome number (M0)", title="Root number distributions across overlapping samples")
    fig.tight_layout()
    fig_boxes = out / "root_number_by_sample.png"
    fig.savefig(fig_boxes, dpi=300)
    fig.savefig(out / "root_number_by_sample.pdf")
    plt.close(fig)
    return [f_summary, f_counts, f_families, f_extremes, fig_hist, out / "root_number_distribution.pdf", fig_boxes, out / "root_number_by_sample.pdf"]


def bootstrap_ci(x: np.ndarray, y: np.ndarray, method: str, rng: np.random.Generator, reps: int) -> tuple[float, float, int]:
    if reps <= 0:
        return np.nan, np.nan, 0
    correlations = []
    for _ in range(reps):
        indices = rng.integers(0, len(x), size=len(x))
        xx, yy = x[indices], y[indices]
        if np.unique(xx).size < 2 or np.unique(yy).size < 2:
            continue
        result = spearmanr(xx, yy).statistic if method == "spearman" else pearsonr(xx, yy).statistic
        if np.isfinite(result):
            correlations.append(float(result))
    if not correlations:
        return np.nan, np.nan, 0
    lo, hi = np.percentile(correlations, [2.5, 97.5])
    return float(lo), float(hi), len(correlations)


def fdr_bh(pvalues: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=pvalues.index, dtype=float)
    valid = pvalues.dropna().sort_values()
    n = len(valid)
    if n:
        values = valid.to_numpy(float) * n / np.arange(1, n + 1)
        values = np.minimum.accumulate(values[::-1])[::-1]
        result.loc[valid.index] = np.clip(values, 0, 1)
    return result


def partial_spearman(x: np.ndarray, y: np.ndarray, family_size: np.ndarray) -> tuple[float, float]:
    """Rank-residual partial correlation, controlling for log(family_size).

    Its p-value uses the approximate t distribution with n-3 df (one control).
    """
    from scipy.stats import rankdata
    n = len(x)
    if n < 5 or np.unique(x).size < 2 or np.unique(y).size < 2 or np.unique(family_size).size < 2:
        return np.nan, np.nan
    control = rankdata(np.log(family_size))
    design = np.column_stack((np.ones(n), control))
    rx = rankdata(x) - design @ np.linalg.lstsq(design, rankdata(x), rcond=None)[0]
    ry = rankdata(y) - design @ np.linalg.lstsq(design, rankdata(y), rcond=None)[0]
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return np.nan, np.nan
    r = float(np.corrcoef(rx, ry)[0, 1])
    if abs(r) >= 1:
        return r, 0.0
    statistic = r * np.sqrt((n - 3) / (1 - r * r))
    return r, float(2 * student_t.sf(abs(statistic), df=n - 3))


def correlations(long_data: pd.DataFrame, out: Path, reps: int, seed: int) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for tr in TRANSITIONS:
        all_data = long_data[long_data.transition == tr]
        for sample, data in (("original", all_data), ("transition_specific", all_data[all_data.in_filtered_sample])):
            x = data["root_number"].to_numpy(float)
            y = data["expected_events"].to_numpy(float)
            entry = {"transition": tr, "sample": sample, "n": len(data),
                     "root_unique": len(np.unique(x)), "events_unique": len(np.unique(y))}
            if len(data) < 4 or len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
                LOGGER.warning("Insufficient variation for %s %s", tr, sample)
                entry.update(spearman_rho=np.nan, spearman_p=np.nan, pearson_r=np.nan, pearson_p=np.nan,
                             spearman_ci_low=np.nan, spearman_ci_high=np.nan,
                             pearson_ci_low=np.nan, pearson_ci_high=np.nan,
                             partial_spearman_rho=np.nan, partial_spearman_p_approx=np.nan)
            else:
                rho, p = spearmanr(x, y)
                r, p_pearson = pearsonr(x, y)
                rho_lo, rho_hi, rho_valid = bootstrap_ci(x, y, "spearman", rng, reps)
                r_lo, r_hi, r_valid = bootstrap_ci(x, y, "pearson", rng, reps)
                partial_rho, partial_p = partial_spearman(x, y, data["family_size"].to_numpy(float))
                entry.update(spearman_rho=float(rho), spearman_p=float(p), pearson_r=float(r),
                             pearson_p=float(p_pearson), spearman_ci_low=rho_lo, spearman_ci_high=rho_hi,
                             pearson_ci_low=r_lo, pearson_ci_high=r_hi,
                             spearman_bootstrap_valid=rho_valid, pearson_bootstrap_valid=r_valid,
                             partial_spearman_rho=partial_rho, partial_spearman_p_approx=partial_p)
            rows.append(entry)
    table = pd.DataFrame(rows)
    table["spearman_p_fdr_bh"] = fdr_bh(table["spearman_p"])
    table["partial_spearman_p_fdr_bh"] = fdr_bh(table["partial_spearman_p_approx"])
    summary_file = out / "correlation_summary.csv"
    table.to_csv(summary_file, index=False)
    family_file = out / "correlation_family_data.csv"
    long_data.to_csv(family_file, index=False)
    fig, axs = plt.subplots(3, 2, figsize=(12.5, 13), squeeze=False)
    for i, tr in enumerate(TRANSITIONS):
        all_data = long_data[long_data.transition == tr]
        xlim = (max(0, all_data.root_number.min() - 1), all_data.root_number.max() + 1)
        yrange = all_data.expected_events.max() - all_data.expected_events.min()
        ylim = (max(0, all_data.expected_events.min() - .05 * yrange), all_data.expected_events.max() + max(.05 * yrange, 1))
        for j, sample in enumerate(("original", "transition_specific")):
            ax = axs[i, j]
            data = all_data if sample == "original" else all_data[all_data.in_filtered_sample]
            if sample == "original":
                excluded = data[~data.in_filtered_sample]
                included = data[data.in_filtered_sample]
                ax.scatter(excluded.root_number, excluded.expected_events, s=34, facecolors="none", edgecolors="0.60", label="Other families")
                ax.scatter(included.root_number, included.expected_events, s=37, color="0.20", alpha=.82, label="Filtered families")
                ax.legend(frameon=False, fontsize=8, loc="upper right")
            else:
                ax.scatter(data.root_number, data.expected_events, s=37, color="0.20", alpha=.82)
            if data.root_number.nunique() >= 2 and data.expected_events.nunique() >= 2:
                # A least-squares line is visualization only; Spearman is the main statistic.
                slope, intercept = np.polyfit(data.root_number, data.expected_events, 1)
                grid = np.linspace(data.root_number.min(), data.root_number.max(), 100)
                ax.plot(grid, slope * grid + intercept, "--", color="0.55", lw=1.3)
            statistic = table[(table["transition"] == tr) & (table["sample"] == sample)].iloc[0]
            p = statistic.spearman_p
            p_label = f"{p:.2g}" if np.isfinite(p) else "NA"
            rho_label = f"{statistic.spearman_rho:.2f}" if np.isfinite(statistic.spearman_rho) else "NA"
            ax.text(.03, .97, f"n={len(data)} | Spearman ρ={rho_label} | p={p_label}",
                    transform=ax.transAxes, va="top", fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .80})
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_xlabel("Inferred root chromosome number (M0)")
            ax.set_ylabel(f"Expected {NAMES[tr].lower()} events (M0)")
            ax.set_title(f"{NAMES[tr]} — {'Original' if sample == 'original' else 'Transition-specific'}")
    fig.tight_layout(h_pad=3, w_pad=2)
    fig_file = out / "correlation_scatterplots.png"
    fig.savefig(fig_file, dpi=300)
    fig.savefig(out / "correlation_scatterplots.pdf")
    plt.close(fig)
    return [summary_file, family_file, fig_file, out / "correlation_scatterplots.pdf"]


def main() -> None:
    args = parse_args()
    if args.bootstrap < 0:
        raise ValueError("--bootstrap must be nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.output_dir / "root_number_events_analysis.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")])
    LOGGER.info("Starting %s; M0 reference: %s", args.run, args.matrix_file)
    matrix, long_data, _ = load_data(args)
    outputs = []
    if args.run in ("exploratory", "all"):
        outputs += exploratory(matrix, long_data, args.output_dir / "exploratory")
    if args.run in ("correlations", "all"):
        outputs += correlations(long_data, args.output_dir / "correlations", args.bootstrap, args.seed)
    LOGGER.info("Saved %s output files", len(outputs))
    for f in outputs:
        LOGGER.info("  %s", f)
    print(f"[✓] Completed '{args.run}' for {len(matrix)} original families; outputs in {args.output_dir}")


if __name__ == "__main__":
    main()
