#!/usr/bin/env python3
"""Stage 3: sensitivity checks for selected Stage 2 binary associations.

Run from the repository root:
  python -m source_code.analysis.characteristics_analysis.analyze_characteristic_sensitivity

Reads Stage 1 and Stage 2 without overwriting them. Checks:
  1. Direction and size of the association in filtered vs overlapping all_95 cohort.
  2. Leave-one-family-out (LOFO) effects within filtered families.
  3. Predictor-specific minimum trait coverage within filtered families.

The five default targets are exploratory, chosen after looking at Stage 2 results.
These checks assess stability, not independent replication or confirmatory tests.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from source_code import constants as core
from source_code.logger import log_run
from source_code.analysis.characteristics_analysis.analyze_characteristic_associations import (
    QUESTIONS, CHARACTERISTICS, TRANSITIONS, stable_seed,
    load_data, load_unique_csv, exact_or_monte_carlo_permutation,
)

DEFAULT_TARGETS = (
    ("gain", "presence", "annuality"),
    ("gain", "presence", "woodiness"),
    ("gain", "direction", "woodiness"),
    ("loss", "presence", "woodiness"),
    ("loss", "direction", "woodiness"),
)


def require_columns(df: pd.DataFrame, columns: set[str], path: Path) -> None:
    missing = columns.difference(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")


def make_group_data(df: pd.DataFrame, question: str, char: str) -> pd.DataFrame:
    outcome, groups = QUESTIONS[question]
    col = CHARACTERISTICS[char]["column"]
    coverage = f"{char}_coverage"
    out = df.loc[df[outcome].isin(groups), ["family", outcome, col, coverage]].copy()
    out[col] = pd.to_numeric(out[col], errors="coerce")
    out[coverage] = pd.to_numeric(out[coverage], errors="coerce")
    out = out.dropna(subset=[col]).rename(columns={outcome: "group", col: "value", coverage: "coverage"})
    if not np.isfinite(out.value).all():
        raise ValueError(f"Nonfinite value for {question}/{char}")
    if not out.coverage.dropna().between(0, 100).all():
        raise ValueError(f"Coverage outside 0–100 for {char}")
    return out


def effect(df: pd.DataFrame, question: str) -> dict:
    _, (g0, g1) = QUESTIONS[question]
    x0 = df.loc[df.group.eq(g0), "value"].to_numpy(dtype=float)
    x1 = df.loc[df.group.eq(g1), "value"].to_numpy(dtype=float)
    return {
        "n_group_1": len(x0), "n_group_2": len(x1),
        "mean_group_1": float(x0.mean()) if len(x0) else np.nan,
        "mean_group_2": float(x1.mean()) if len(x1) else np.nan,
        "mean_difference": float(x1.mean() - x0.mean()) if len(x0) and len(x1) else np.nan,
    }


def check_stage2_consistency(current: dict, original: pd.Series, key: tuple[str, str, str], cohort: str) -> None:
    for col, value in [("n_group_1", current["n_group_1"]), ("n_group_2", current["n_group_2"])]:
        if int(original[col]) != value:
            raise ValueError(f"Stage 2 mismatch {cohort}/{key}: {col}={value} vs {original[col]}")
    if not np.isclose(current["mean_difference"], original["mean_difference_group_2_minus_1"], atol=1e-7, rtol=1e-8):
        raise ValueError(f"Stage 2 effect mismatch {cohort}/{key}: {current['mean_difference']} vs {original['mean_difference_group_2_minus_1']}")


def compare_cohorts(stage2: pd.DataFrame, targets: list[tuple[str, str, str]]) -> pd.DataFrame:
    rows = []
    for transition, question, char in targets:
        matches = {}
        for cohort in ("filtered", "all_95"):
            s = stage2.loc[(stage2.cohort == cohort) & (stage2.transition == transition)
                           & (stage2.question == question) & (stage2.characteristic == char)]
            if len(s) != 1:
                raise ValueError(f"Missing/duplicate Stage 2 row for {cohort}/{transition}/{question}/{char}")
            matches[cohort] = s.iloc[0]
        f, a = matches["filtered"], matches["all_95"]
        ef, ea = float(f.mean_difference_group_2_minus_1), float(a.mean_difference_group_2_minus_1)
        rows.append({
            "transition": transition, "question": question, "characteristic": char,
            "group_1": f.group_1, "group_2": f.group_2,
            "filtered_n_group_1": int(f.n_group_1), "filtered_n_group_2": int(f.n_group_2),
            "all_95_n_group_1": int(a.n_group_1), "all_95_n_group_2": int(a.n_group_2),
            "filtered_mean_difference": ef, "all_95_mean_difference": ea,
            "filtered_p": f.p_permutation, "all_95_p": a.p_permutation,
            "filtered_q": f.q_bh, "all_95_q": a.q_bh,
            "same_direction": bool(np.isfinite(ef) and np.isfinite(ea) and np.sign(ef) == np.sign(ea)),
            "difference_all95_minus_filtered": ea - ef,
            "note": "overlapping cohorts; not an independent replication",
        })
    return pd.DataFrame(rows)


def leave_one_out(df: pd.DataFrame, question: str, key: tuple[str, str, str]) -> tuple[pd.DataFrame, dict]:
    baseline = effect(df, question)
    base = baseline["mean_difference"]
    records = []
    for family in sorted(df.family.unique()):
        removed = df.loc[df.family.eq(family)].iloc[0]
        subset = df.loc[~df.family.eq(family)]
        now = effect(subset, question)
        records.append({"transition": key[0], "question": key[1], "characteristic": key[2],
                        "removed_family": family, "removed_group": removed.group,
                        **now,
                        "change_from_full": now["mean_difference"] - base,
                        "sign_reversed": bool(np.isfinite(now["mean_difference"]) and np.sign(now["mean_difference"]) != np.sign(base))})
    loo = pd.DataFrame(records)
    finite = loo.mean_difference.dropna()
    summary = {"transition": key[0], "question": key[1], "characteristic": key[2],
               "baseline_mean_difference": base,
               "n_families": len(df), "n_lofo_evaluated": len(loo),
               "n_sign_reversals": int(loo.sign_reversed.sum()),
               "min_lofo_effect": float(finite.min()) if not finite.empty else np.nan,
               "max_lofo_effect": float(finite.max()) if not finite.empty else np.nan,
               "max_absolute_change": float(loo.change_from_full.abs().max()) if not finite.empty else np.nan,
               "most_influential_family": str(loo.loc[loo.change_from_full.abs().idxmax(), "removed_family"]) if not finite.empty else "",
               "interpretation": "LOFO measures sensitivity to single-family deletion; no new significance tests"}
    return loo, summary


def coverage_sensitivity(df: pd.DataFrame, question: str, key: tuple[str, str, str],
                         thresholds: list[float], permutations: int, exact_limit: int, seed: int) -> pd.DataFrame:
    base = effect(df, question)
    rows = []
    for cutoff in thresholds:
        retained = df.loc[df.coverage.ge(cutoff).fillna(False)].copy()
        now = effect(retained, question)
        row = {"transition": key[0], "question": key[1], "characteristic": key[2],
               "min_coverage_pct": cutoff, "n_original": len(df), "n_retained": len(retained),
               "n_excluded": len(df) - len(retained), "n_missing_coverage": int(df.coverage.isna().sum()),
               **now, "baseline_mean_difference": base["mean_difference"],
               "effect_change": now["mean_difference"] - base["mean_difference"],
               "same_direction": bool(np.isfinite(now["mean_difference"]) and np.sign(now["mean_difference"]) == np.sign(base["mean_difference"])),
               "p_permutation_exploratory": np.nan, "permutation_method": "not_tested", "n_permutations": 0,
               "status": "estimated"}
        if min(now["n_group_1"], now["n_group_2"]) == 0:
            row["status"] = "single_group_after_filter"
        else:
            if min(now["n_group_1"], now["n_group_2"]) < 5:
                row["status"] = "sparse_group_caution"
            _, (g0, g1) = QUESTIONS[question]
            x0 = retained.loc[retained.group.eq(g0), "value"].to_numpy(dtype=float)
            x1 = retained.loc[retained.group.eq(g1), "value"].to_numpy(dtype=float)
            if np.ptp(np.concatenate((x0, x1))) < 1e-12:
                row["status"] = "constant_predictor"
            else:
                rng = np.random.default_rng(stable_seed(seed, *key, str(cutoff), "coverage"))
                p, method, n = exact_or_monte_carlo_permutation(x0, x1, permutations, rng, exact_limit)
                row.update({"p_permutation_exploratory": p, "permutation_method": method, "n_permutations": n})
        rows.append(row)
    return pd.DataFrame(rows)


def plots(cohorts: pd.DataFrame, loo: pd.DataFrame, coverage: pd.DataFrame, dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for key, r in cohorts.groupby(["transition", "question", "characteristic"], sort=False):
        r = r.iloc[0]
        t, q, c = key
        sl = loo.loc[(loo.transition == t) & (loo.question == q) & (loo.characteristic == c)].sort_values("mean_difference")
        sc = coverage.loc[(coverage.transition == t) & (coverage.question == q) & (coverage.characteristic == c)].sort_values("min_coverage_pct")
        fig, axes = plt.subplots(1, 2, figsize=(12, max(4.2, 0.2 * len(sl) + 1.5)), constrained_layout=True)
        ax = axes[0]
        y = np.arange(len(sl))
        ax.scatter(sl.mean_difference, y, s=15, color="#16857C")
        ax.axvline(r.filtered_mean_difference, color="black", ls="--", label="Filtered full-data effect")
        ax.axvline(0, color="grey", lw=1)
        ax.set_yticks(y, sl.removed_family, fontsize=6)
        ax.set_xlabel("Group 2 − group 1 (percentage points)")
        ax.set_title("Leave one family out")
        ax.grid(axis="x", alpha=.15)
        ax = axes[1]
        ax.plot(sc.min_coverage_pct, sc.mean_difference, marker="o", color="#16857C")
        ax.axhline(r.filtered_mean_difference, color="black", ls="--", label="Filtered full-data effect")
        ax.axhline(0, color="grey", lw=1)
        for row in sc.itertuples():
            ax.annotate(f"n={row.n_group_1}/{row.n_group_2}", (row.min_coverage_pct, row.mean_difference),
                        xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(sc.min_coverage_pct)
        ax.set_xlabel("Minimum predictor-specific trait coverage (%)")
        ax.set_ylabel("Group 2 − group 1 (percentage points)")
        ax.set_title("Coverage threshold sensitivity")
        ax.grid(alpha=.15)
        fig.suptitle(f"{t.capitalize()} · {q.capitalize()} · {c.capitalize()} | filtered families\nGroup 1={r.group_1}; group 2={r.group_2} · all_95 effect={r.all_95_mean_difference:.2f} pp (overlapping)")
        outfile = dest / f"{t}_{q}_{c}_sensitivity.png"
        fig.savefig(outfile, dpi=180)
        plt.close(fig)
        written.append(outfile)
    return written


def write_report(path: Path, comparisons: pd.DataFrame, loo: pd.DataFrame,
                 loo_summary: pd.DataFrame, coverage: pd.DataFrame, seed: int) -> None:
    lines = ["STAGE 3 — EXPLORATORY SENSITIVITY OF STAGE 2 BINARY ASSOCIATIONS", "=" * 76,
             "", "Filtered = primary; all_95 = exploratory overlapping cohort, NOT independent replication.",
             "Targets were selected after inspecting Stage 2: these are post-hoc robustness checks.",
             "The outcome categories are unchanged; Ignore is excluded for Q1; Q2/Q3 use H1 only.",
             "LOFO reports effect changes but does not perform repeated significance tests.",
             "Coverage thresholds use predictor-specific classified-species coverage (not joint coverage).",
             f"Monte Carlo random seed: {seed}; permutation p-values after coverage filters are exploratory, unadjusted.",
             "No phylogenetic or family-size adjustments are performed.", ""]
    for row in comparisons.itertuples():
        m = (loo_summary.transition.eq(row.transition) & loo_summary.question.eq(row.question) & loo_summary.characteristic.eq(row.characteristic))
        ls = loo_summary.loc[m].iloc[0]
        cr = coverage.loc[(coverage.transition == row.transition) & (coverage.question == row.question) & (coverage.characteristic == row.characteristic)]
        lines.extend([f"{row.transition.upper()} / {row.question} / {row.characteristic}", "-" * 76,
                      f"Group 2 − group 1: {row.group_2} − {row.group_1}",
                      f"Filtered: n={row.filtered_n_group_1}/{row.filtered_n_group_2}; mean difference={row.filtered_mean_difference:+.3f} pp; Stage 2 p={row.filtered_p:.4g}, q={row.filtered_q:.4g}",
                      f"All 95:  n={row.all_95_n_group_1}/{row.all_95_n_group_2}; mean difference={row.all_95_mean_difference:+.3f} pp; Stage 2 p={row.all_95_p:.4g}, q={row.all_95_q:.4g}",
                      f"Same effect direction across overlapping cohorts: {row.same_direction}",
                      f"LOFO: min={ls.min_lofo_effect:+.3f}, max={ls.max_lofo_effect:+.3f} pp; sign reversals={ls.n_sign_reversals}; largest change={ls.max_absolute_change:.3f} pp (remove {ls.most_influential_family})",
                      "Coverage threshold results:"])
        for r in cr.itertuples():
            fmt = lambda v: "NA" if not np.isfinite(v) else f"{v:+.3f}"
            p = "NA" if not np.isfinite(r.p_permutation_exploratory) else f"{r.p_permutation_exploratory:.4g}"
            lines.append(f"  >= {r.min_coverage_pct:g}%: retained {r.n_retained}/{r.n_original} (groups {r.n_group_1}/{r.n_group_2}), difference={fmt(r.mean_difference)} pp, p={p}; {r.status}")
        lines.append("")
    lines.extend(["INTERPRETATION", "-" * 76,
                  "Consistency of sign does not imply statistical significance or remove selection bias.",
                  "Coverage filtering may change the family composition and exacerbate sparse groups.",
                  "No additional significance claims should be made from threshold-by-threshold p-values.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    base = core.ANALYSIS_DIR / "family_characteristics/association_analysis"
    parser.add_argument("--stage1", type=Path, default=base / "stage1")
    parser.add_argument("--stage2", type=Path, default=base / "stage2")
    parser.add_argument("--output", type=Path, default=base / "stage3_sensitivity")
    parser.add_argument("--all-comparisons", action="store_true", help="Assess all 18 comparisons instead of the five post-hoc targets")
    parser.add_argument("--coverage-thresholds", nargs="+", type=float, default=[50.0, 75.0, 90.0])
    parser.add_argument("--permutations", type=int, default=9999)
    parser.add_argument("--exact-limit", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.permutations < 100 or args.exact_limit < 0 or not args.coverage_thresholds or any(not 0 <= x <= 100 for x in args.coverage_thresholds):
        parser.error("permutations >= 100, exact-limit >= 0, coverage thresholds within 0..100")
    thresholds = sorted(set(args.coverage_thresholds))
    if len(thresholds) != len(args.coverage_thresholds):
        parser.error("Duplicate coverage thresholds")
    chars = ("annuality", "woodiness")
    trait_path = args.stage1 / "family_characteristics_all_95.csv"
    traits = load_unique_csv(trait_path, ("family", *chars, *(f"{c}_coverage" for c in chars)))
    if len(traits) != 95:
        raise ValueError(f"Expected 95 family characteristics; found {len(traits)}")
    result_path = args.stage2 / "associations_all_results.csv"
    if not result_path.exists():
        raise FileNotFoundError(f"Run Stage 2 first: {result_path}")
    stage2 = pd.read_csv(result_path)
    require_columns(stage2, {"cohort", "transition", "question", "characteristic", "group_1", "group_2", "n_group_1", "n_group_2", "mean_difference_group_2_minus_1", "p_permutation", "q_bh"}, result_path)
    if stage2.duplicated(["cohort", "transition", "question", "characteristic"]).any():
        raise ValueError("Duplicate Stage 2 result rows")
    if args.all_comparisons:
        targets = [(t, q, c) for t in TRANSITIONS for q in QUESTIONS for c in chars]
    else:
        targets = list(DEFAULT_TARGETS)
    compare = compare_cohorts(stage2, targets)
    loo_all, loo_summaries, coverage_all = [], [], []
    sources = [trait_path, result_path]
    for transition, question, char in targets:
        key = (transition, question, char)
        for cohort in ("filtered", "all_95"):
            path = args.stage1 / "inference_by_cohort" / cohort / f"{transition}_inference.csv"
            sources.append(path)
            data = load_data(args.stage1, cohort, transition, traits, [char, f"{char}_coverage"])
            filtered = make_group_data(data, question, char)
            row = stage2.loc[(stage2.cohort.eq(cohort)) & (stage2.transition.eq(transition)) & (stage2.question.eq(question)) & (stage2.characteristic.eq(char))].iloc[0]
            check_stage2_consistency(effect(filtered, question), row, key, cohort)
            if cohort == "filtered":
                loo, summary = leave_one_out(filtered, question, key)
                loo_all.append(loo)
                loo_summaries.append(summary)
                coverage_all.append(coverage_sensitivity(filtered, question, key, thresholds, args.permutations, args.exact_limit, args.seed))
    lofo = pd.concat(loo_all, ignore_index=True)
    ls = pd.DataFrame(loo_summaries)
    cov = pd.concat(coverage_all, ignore_index=True)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    generated = []
    for name, df in [("cohort_comparison.csv", compare), ("leave_one_family_out.csv", lofo),
                     ("leave_one_family_out_summary.csv", ls), ("coverage_sensitivity.csv", cov)]:
        path = out / name
        df.to_csv(path, index=False)
        generated.append(path)
    report = out / "sensitivity_summary.txt"
    write_report(report, compare, lofo, ls, cov, args.seed)
    generated.append(report)
    if not args.no_plots:
        generated += plots(compare, lofo, cov, out / "figures")
    manifest = out / "sensitivity_manifest.json"
    manifest.write_text(json.dumps({"stage1": str(args.stage1), "stage2": str(args.stage2),
                                   "targets": [list(k) for k in targets], "coverage_thresholds": thresholds,
                                   "permutations": args.permutations, "seed": args.seed,
                                   "type": "exploratory post-hoc sensitivity", "sources": sorted(set(map(str, sources)))}, indent=2), encoding="utf-8")
    generated.append(manifest)
    log_run(step="analysis", script=Path(__file__),
            params={"run": "characteristic_association_sensitivity", "comparisons": len(targets),
                    "coverage_thresholds": str(thresholds), "seed": args.seed,
                    "permutations": args.permutations},
            outputs=[str(x) for x in generated],
            description="Explore all_95 overlap, leave-one-family-out stability, and predictor-specific trait-coverage sensitivity for Stage 2 associations.",
            notes="Post-hoc; no independent replication, phylogenetic correction, or multiplicity correction for coverage thresholds.",
            log_relative_path=Path("family_characteristics") / "association_stage3_sensitivity.log")
    print(f"Stage 3 sensitivity outputs: {out}")
    print(f"Summary: {report}")
    print(compare[["transition", "question", "characteristic", "filtered_mean_difference", "all_95_mean_difference", "same_direction"]].to_string(index=False))
    print("\nLOFO summary:")
    print(ls[["transition", "question", "characteristic", "n_sign_reversals", "max_absolute_change", "most_influential_family"]].to_string(index=False))


if __name__ == "__main__":
    main()
