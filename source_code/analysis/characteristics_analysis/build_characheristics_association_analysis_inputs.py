#!/usr/bin/env python3
"""Stage 1: validate ChromEvol outcomes and describe binary association inputs.

Run from project root:
 python -m source_code.analysis.characteristics_analysis.build_characheristics_association_analysis_inputs

The original 95-family cohort is exploratory. The dupl/gain/loss filtered
cohorts are the main inferential populations. No association tests are run.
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
from source_code.analysis import analysis_constants as ac
from source_code.logger import log_run

FILTER_TAG = "range25_events15_size50"
TRANSITIONS = (core.LABEL_DUPL, core.LABEL_GAIN, core.LABEL_LOSS)
COHORTS = ("all_95", "filtered")
EXPECTED_N = {"all_95": 95, "filtered": {"dupl": 60, "gain": 29, "loss": 51}}
QUESTIONS = {
    "presence": ("dependence", ("H0", "H1")),
    "form": ("function", (core.LABEL_LINEAR, core.LABEL_EXP)),
    "direction": ("direction", (ac.NEGATIVE_SLOPE_LABEL, ac.POSITIVE_SLOPE_LABEL)),
}
CHARACTERISTICS = {
    "annuality": {"column": "life_cycle_pct_annual_among_known", "coverage": "life_cycle_pct_known", "label": "Annual species (%)"},
    "woodiness": {"column": "woodiness_pct_woody_among_known", "coverage": "woodiness_pct_known", "label": "Woody species (%)"},
}
SOURCE_TRAITS = core.ANALYSIS_DIR / "family_characteristics/poppenwimer/assembled_traits/subsets/all_95/family_traits_master.csv"
ALL_LIST = core.INPUT_DATA_DIR / "families_for_analysis.txt"
FILTERED_LISTS = core.INPUT_DATA_DIR / "filtered_families" / FILTER_TAG
FILTERED_EVOLUTION = core.ANALYSIS_DIR / "exponential_vs_linear_filtered" / FILTER_TAG
ALL_EVOLUTION = core.ANALYSIS_DIR / "exponential_vs_linear"
ORIGINAL_BASELINE = core.ANALYSIS_DIR / "baseline_models"
FILTERED_BASELINE = core.ANALYSIS_DIR / "baseline_models_filtered" / FILTER_TAG


def read_families(path: Path) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    names = [s.strip().casefold() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip() and not s.lstrip().startswith("#")]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate families in {path}")
    return set(names)


def read_unique_csv(path: Path, family_col: str, required: tuple[str, ...]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required source: {path}")
    df = pd.read_csv(path)
    absent = set((family_col, *required)) - set(df.columns)
    if absent:
        raise ValueError(f"Missing columns in {path}: {sorted(absent)}")
    df = df.rename(columns={family_col: "family"}).copy()
    df["family"] = df["family"].astype("string").str.strip().str.casefold()
    if df.family.isna().any() or df.family.eq("").any() or df.family.duplicated().any():
        raise ValueError(f"Invalid or duplicated family identifiers in {path}")
    return df


def check_membership(df: pd.DataFrame, expected: set[str], path: Path) -> None:
    observed = set(df.family)
    if observed != expected:
        raise ValueError(f"Family membership mismatch in {path}: missing={sorted(expected-observed)}, extra={sorted(observed-expected)}")


def load_characteristics() -> pd.DataFrame:
    expected = read_families(ALL_LIST)
    if len(expected) != 95:
        raise ValueError(f"Expected 95 original families; got {len(expected)}")
    req = tuple(v[k] for v in CHARACTERISTICS.values() for k in ("column", "coverage"))
    traits = read_unique_csv(SOURCE_TRAITS, "family", req)
    check_membership(traits, expected, SOURCE_TRAITS)
    for trait, meta in CHARACTERISTICS.items():
        traits[trait] = pd.to_numeric(traits[meta["column"]], errors="coerce")
        traits[f"{trait}_coverage"] = pd.to_numeric(traits[meta["coverage"]], errors="coerce")
        for col in (trait, f"{trait}_coverage"):
            if traits[col].notna().any() and not traits[col].dropna().between(0, 100).all():
                raise ValueError(f"Out of range 0–100: {col}")
    return traits.sort_values("family").reset_index(drop=True)


def load_inference(cohort: str, transition: str) -> tuple[pd.DataFrame, list[Path]]:
    # Preserve three independent transition files within each cohort; never create
    # an artificial 285-row inference master.
    base = ALL_EVOLUTION if cohort == "all_95" else FILTERED_EVOLUTION
    model = base / transition / "model_selection" / f"{transition}_chosen_model_with_exp_with_ignore.csv"
    slope_path = base / transition / "slope_analysis/tables" / f"{transition}_exp_lin_slope_plotting_table.csv"
    baseline = (ORIGINAL_BASELINE if cohort == "all_95" else FILTERED_BASELINE) / transition / f"{transition}_constant_features_summary.csv"
    wanted = read_families(ALL_LIST if cohort == "all_95" else FILTERED_LISTS / f"{transition}_families.txt")
    expected_n = 95 if cohort == "all_95" else EXPECTED_N["filtered"][transition]
    if len(wanted) != expected_n:
        raise ValueError(f"{cohort}/{transition}: expected {expected_n} families, found {len(wanted)}")
    if cohort == "filtered" and "meliaceae" in wanted:
        raise ValueError("Meliaceae must be excluded from informative filtered subsets")
    chosen = read_unique_csv(model, core.FAMILY_NAME_COL, (ac.CHOSEN_FUNCTION_LABEL_COL, core.AICC_COL, ac.DELTA_AICC_COL, ac.BEST_AKAIKE_WEIGHT_COL))
    slopes = read_unique_csv(slope_path, core.FAMILY_NAME_COL, ("overall_chosen_model", "lin_slope_p2_tree_scale_corrected", "exp_effective_slope_tree_scale_corrected"))
    features = read_unique_csv(baseline, core.FAMILY_NAME_COL, (core.ROOT_CHROM_NUM_COL, ac.NUM_OF_EVENTS_COL, core.FAMILY_SIZE_COL, core.MIN_CHROM_COL, core.MAX_CHROM_COL, core.DIFF_COL, core.STD_CHROM_COL))
    for path, df in ((model, chosen), (slope_path, slopes), (baseline, features)):
        check_membership(df, wanted, path)
    chosen["chosen_model"] = chosen[ac.CHOSEN_FUNCTION_LABEL_COL].astype("string").str.strip().str.casefold()
    allowed = {core.LABEL_CONSTANT, core.LABEL_LINEAR, core.LABEL_EXP, core.LABEL_IGNORE}
    if not set(chosen.chosen_model.dropna()).issubset(allowed) or chosen.chosen_model.isna().any():
        raise ValueError(f"Unrecognized model labels in {model}: {chosen.chosen_model.unique().tolist()}")
    checked = chosen[["family", "chosen_model"]].merge(slopes[["family", "overall_chosen_model"]], on="family", validate="one_to_one")
    different = checked.chosen_model.ne(checked.overall_chosen_model.astype("string").str.strip().str.casefold()).fillna(True)
    if different.any():
        raise ValueError(f"Chosen-model vs slope-table discrepancy {cohort}/{transition}: {checked.loc[different, 'family'].tolist()}")
    chosen["dependence"] = chosen.chosen_model.map({core.LABEL_CONSTANT: "H0", core.LABEL_LINEAR: "H1", core.LABEL_EXP: "H1"}).astype("string")
    chosen["function"] = chosen.chosen_model.where(chosen.chosen_model.isin([core.LABEL_LINEAR, core.LABEL_EXP]))
    chosen = chosen.merge(slopes.drop(columns="overall_chosen_model"), on="family", validate="one_to_one")
    selected = chosen["function"]
    chosen["selected_slope_corrected"] = np.nan
    for label, name in ((core.LABEL_LINEAR, "lin_slope_p2_tree_scale_corrected"), (core.LABEL_EXP, "exp_effective_slope_tree_scale_corrected")):
        mask = selected.eq(label).fillna(False)
        chosen.loc[mask, "selected_slope_corrected"] = pd.to_numeric(chosen.loc[mask, name], errors="coerce")
    chosen["direction"] = pd.Series(pd.NA, index=chosen.index, dtype="string")
    chosen.loc[chosen.selected_slope_corrected.gt(0), "direction"] = ac.POSITIVE_SLOPE_LABEL
    chosen.loc[chosen.selected_slope_corrected.lt(0), "direction"] = ac.NEGATIVE_SLOPE_LABEL
    chosen.loc[selected.notna() & chosen.selected_slope_corrected.eq(0), "direction"] = "zero_slope"
    chosen.loc[selected.notna() & chosen.selected_slope_corrected.isna(), "direction"] = "unresolved"
    meta_columns = ["family", core.ROOT_CHROM_NUM_COL, ac.NUM_OF_EVENTS_COL, core.FAMILY_SIZE_COL, core.MIN_CHROM_COL, core.MAX_CHROM_COL, core.DIFF_COL, core.STD_CHROM_COL]
    chosen = chosen.merge(features[meta_columns], on="family", validate="one_to_one", suffixes=("", "_constant"))
    chosen.insert(1, "transition", transition)
    chosen.insert(1, "cohort", cohort)
    chosen["is_informative"] = cohort == "filtered"
    return chosen.sort_values("family").reset_index(drop=True), [model, slope_path, baseline]


def analyze_descriptively(inference: pd.DataFrame, traits: pd.DataFrame, cohort: str, transition: str):
    joined = inference[["family", "cohort", "transition", "dependence", "function", "direction", "chosen_model"]].merge(traits[["family", *CHARACTERISTICS.keys(), *(f"{x}_coverage" for x in CHARACTERISTICS)]], on="family", how="left", validate="one_to_one", indicator=True)
    if not joined._merge.eq("both").all():
        raise ValueError(f"Unmatched characteristic rows for {cohort}/{transition}")
    joined.drop(columns="_merge", inplace=True)
    counts, values, feasibility, cross = [], [], [], []
    h1 = joined[joined.dependence.eq("H1")]
    for f in (core.LABEL_LINEAR, core.LABEL_EXP):
        for d in (ac.NEGATIVE_SLOPE_LABEL, ac.POSITIVE_SLOPE_LABEL, "zero_slope", "unresolved"):
            cross.append({"cohort": cohort, "transition": transition, "function": f, "direction": d, "n": int(((h1.function == f) & (h1.direction == d)).sum())})
    for question, (outcome, groups) in QUESTIONS.items():
        available = joined if question == "presence" else h1
        eligible = available.loc[available[outcome].isin(groups)].copy()
        n_omitted = len(available) - len(eligible)
        counted = eligible[outcome].value_counts().reindex(groups, fill_value=0)
        for g in groups:
            counts.append({"cohort": cohort, "transition": transition, "question": question, "outcome": outcome, "group": g, "n": int(counted[g]), "classified_n": len(eligible), "percent_of_classified": 100*counted[g]/len(eligible) if len(eligible) else np.nan, "excluded_unresolved_n": n_omitted})
        for trait in CHARACTERISTICS:
            observed_groups = []
            for g in groups:
                block = eligible.loc[eligible[outcome].eq(g)]
                v = pd.to_numeric(block[trait], errors="coerce").dropna()
                coverage = pd.to_numeric(block[f"{trait}_coverage"], errors="coerce").dropna()
                observed_groups.append(v)
                values.append({"cohort": cohort, "transition": transition, "question": question, "characteristic": trait, "group": g, "n_outcome": int(counted[g]), "n_known": len(v), "n_missing": int(counted[g])-len(v), "mean": v.mean(), "std": v.std(), "median": v.median(), "q25": v.quantile(.25), "q75": v.quantile(.75), "min": v.min(), "max": v.max(), "n_unique": v.nunique(), "n_zero": int(v.eq(0).sum()), "n_hundred": int(v.eq(100).sum()), "median_coverage": coverage.median(), "n_coverage_below_50": int(coverage.lt(50).sum())})
            ns = [len(v) for v in observed_groups]
            all_obs = pd.concat(observed_groups, ignore_index=True)
            status = "single_group" if min(counted) == 0 else "sparse_group" if min(ns) < 5 else "limited_predictor_variation" if all_obs.nunique() < 2 else "inspect_for_testing"
            feasibility.append({"cohort": cohort, "transition": transition, "question": question, "characteristic": trait, "group_1": groups[0], "group_2": groups[1], "n_total_classified": len(eligible), "n_group_1": int(counted.iloc[0]), "n_group_2": int(counted.iloc[1]), "n_trait_known_group_1": ns[0], "n_trait_known_group_2": ns[1], "minority_group_n": int(min(counted)), "status": status})
    return joined, counts, values, feasibility, cross


def save_balance_plots(df: pd.DataFrame, out: Path) -> list[Path]:
    paths = []
    for cohort in COHORTS:
        subset = df[df.cohort.eq(cohort)]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
        for ax, (question, (_, groups)) in zip(axes, QUESTIONS.items()):
            data = subset.loc[subset.question.eq(question)]
            x = np.arange(len(TRANSITIONS))
            bottom = np.zeros(len(x))
            for group in groups:
                y = np.array([int(data.loc[data.transition.eq(t) & data.group.eq(group), "n"].sum()) for t in TRANSITIONS])
                bars = ax.bar(x, y, bottom=bottom, label=group, color=({"H0": "#8A8A8A", "H1": "#4DBBD5", "linear": "#1F4E79", "exponential": "#4DBBD5", "negative": "#B090E0", "positive": "#EDC353"}[group]))
                for rect, n, b in zip(bars, y, bottom):
                    if n:
                        ax.text(rect.get_x()+rect.get_width()/2, b+n/2, str(n), ha="center", va="center", fontsize=9)
                bottom += y
            ax.set_xticks(x, ["Duplication", "Gain", "Loss"])
            ax.set_title(question.capitalize())
            ax.set_ylabel("Number of families")
            ax.legend(fontsize=8)
        fig.suptitle(f"ChromEvol outcomes | {cohort} {'(exploratory)' if cohort == 'all_95' else '(informative subset)'}")
        target = out / f"outcome_balance_{cohort}.png"
        fig.savefig(target, dpi=200)
        plt.close(fig)
        paths.append(target)
    return paths


def save_characteristic_plots(joined_datasets: dict[tuple[str, str], pd.DataFrame], out: Path) -> list[Path]:
    paths = []
    rng = np.random.default_rng(20261117)
    for cohort in COHORTS:
        for trait, meta in CHARACTERISTICS.items():
            fig, axes = plt.subplots(3, 3, figsize=(13, 11), sharey=True, constrained_layout=True)
            for i, transition in enumerate(TRANSITIONS):
                data = joined_datasets[cohort, transition]
                for j, (question, (outcome, groups)) in enumerate(QUESTIONS.items()):
                    ax = axes[i, j]
                    subset = data if question == "presence" else data[data.dependence.eq("H1")]
                    for k, group in enumerate(groups):
                        vals = pd.to_numeric(subset.loc[subset[outcome].eq(group), trait], errors="coerce").dropna().to_numpy(dtype=float)
                        if len(vals):
                            x = k + rng.uniform(-.12, .12, size=len(vals))
                            ax.scatter(x, vals, s=24, alpha=.75, color=(["#555555", "#16857c"][k]), zorder=3)
                            if len(vals) > 1:
                                med = np.median(vals)
                                ax.plot([k-.20, k+.20], [med, med], color="black", linewidth=2.5, zorder=4)
                        ax.text(k, 105, f"n={len(vals)}", ha="center", va="bottom", fontsize=8)
                    ax.set_xticks([0, 1], groups)
                    ax.set_ylim(-5, 116)
                    if i == 0:
                        ax.set_title(question.capitalize())
                    if j == 0:
                        ax.set_ylabel(f"{transition.capitalize()}\n{meta['label']}")
                    ax.grid(axis="y", alpha=.16)
            fig.suptitle(f"{meta['label']} by ChromEvol outcome | {cohort}{' (exploratory)' if cohort == 'all_95' else ''}")
            target = out / f"{trait}_by_outcome_{cohort}.png"
            fig.savefig(target, dpi=200)
            plt.close(fig)
            paths.append(target)
    return paths


def fmt(value: object, digits: int = 2) -> str:
    return "NA" if pd.isna(value) else f"{float(value):.{digits}f}"


def write_report(path: Path, all_balance: pd.DataFrame, all_desc: pd.DataFrame, all_feas: pd.DataFrame, checks: dict) -> None:
    lines = ["STAGE 1 — CHROMEVOL ASSOCIATION INPUTS: DESCRIPTIVE REPORT", "=" * 65, "", "Scope: Q1 presence (H0/H1), Q2 form (Linear/Exponential), Q3 direction (Negative/Positive).", "No association tests, p-values, or confidence intervals are calculated.", "all_95 = exploratory original cohort; filtered = primary informative cohort.", "Meliaceae is retained in all_95 and intentionally excluded from filtered cohorts.", ""]
    for cohort in COHORTS:
        lines.extend([f"COHORT: {cohort}", "-" * 65])
        for t in TRANSITIONS:
            check = checks[cohort][t]
            lines.append(f"\n{t.upper()} — N={check['n_families']}, H0={check['h0']}, H1={check['h1']}, Ignore={check['ignore']}, unresolved H1 direction={check['unresolved_direction_h1']}")
            for question, (_, groups) in QUESTIONS.items():
                two = all_balance[(all_balance.cohort == cohort) & (all_balance.transition == t) & (all_balance.question == question)].set_index("group")
                g1, g2 = groups
                a,b = int(two.loc[g1, "n"]), int(two.loc[g2, "n"])
                lines.append(f"  {question}: {g1}={a}, {g2}={b}; minority N={min(a,b)}" + (" [SPARSE: <5]" if min(a,b) < 5 else ""))
                for trait in CHARACTERISTICS:
                    rows = all_desc[(all_desc.cohort == cohort) & (all_desc.transition == t) & (all_desc.question == question) & (all_desc.characteristic == trait)].set_index("group")
                    r1,r2 = rows.loc[g1],rows.loc[g2]
                    lines.append(f"    {trait}: {g1} median={fmt(r1['median'])}, IQR=[{fmt(r1['q25'])}, {fmt(r1['q75'])}], known={int(r1['n_known'])}; {g2} median={fmt(r2['median'])}, IQR=[{fmt(r2['q25'])}, {fmt(r2['q75'])}], known={int(r2['n_known'])}")
            warnings = all_feas[(all_feas.cohort == cohort) & (all_feas.transition == t) & (all_feas.status != "inspect_for_testing")]
            if len(warnings):
                lines.append("  Diagnostic flags: " + "; ".join(f"{row.question}/{row.characteristic}={row.status}" for row in warnings.itertuples()))
        lines.append("")
    lines += ["INTERPRETATION NOTES", "-" * 65, "1. H0/H1 selections are AICc-based classifications, not biological certainty.", "2. Q2 and Q3 restrict the denominator to H1 families.", "3. The 95-family cohort and filtered cohorts overlap: they are not independent samples.", "4. No formal inference should be drawn from between-cohort descriptive differences.", "5. Sparse outcome groups and predictor missingness must be assessed before tests.", "6. Some family characteristics may be inferred from ChromEvol, not independently observed.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=core.ANALYSIS_DIR / "family_characteristics/association_analysis/stage1")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    infer_dir = output / "inference_by_cohort"
    fig_dir = output / "figures"
    fig_dir.mkdir(exist_ok=True)
    outputs: list[Path] = []
    traits = load_characteristics()
    traits_path = output / "family_characteristics_all_95.csv"
    traits.to_csv(traits_path, index=False)
    outputs.append(traits_path)
    checks: dict = {}
    joined_datasets = {}
    count_rows = []; desc_rows = []; feasibility_rows = []; cross_rows = []
    input_paths = [SOURCE_TRAITS, ALL_LIST]
    for cohort in COHORTS:
        checks[cohort] = {}
        directory = infer_dir / cohort
        directory.mkdir(parents=True, exist_ok=True)
        for transition in TRANSITIONS:
            inference, paths = load_inference(cohort, transition)
            input_paths.extend(paths)
            saved = directory / f"{transition}_inference.csv"
            inference.to_csv(saved, index=False)
            outputs.append(saved)
            joined, counts, desc, feas, cross = analyze_descriptively(inference, traits, cohort, transition)
            joined_datasets[cohort, transition] = joined
            count_rows.extend(counts); desc_rows.extend(desc); feasibility_rows.extend(feas); cross_rows.extend(cross)
            checks[cohort][transition] = {
                "n_families": len(inference),
                "h0": int(inference.dependence.eq("H0").sum()),
                "h1": int(inference.dependence.eq("H1").sum()),
                "ignore": int(inference.chosen_model.eq(core.LABEL_IGNORE).sum()),
                "zero_slope_h1": int(inference.direction.eq("zero_slope").sum()),
                "unresolved_direction_h1": int(inference.direction.eq("unresolved").sum()),
                "family_list_verified": True,
            }
    data_tables = {
        "outcome_balance.csv": pd.DataFrame(count_rows),
        "characteristic_descriptives.csv": pd.DataFrame(desc_rows),
        "analysis_feasibility.csv": pd.DataFrame(feasibility_rows),
        "function_direction_crosstab.csv": pd.DataFrame(cross_rows),
    }
    for name, table in data_tables.items():
        path = output / name
        table.to_csv(path, index=False)
        outputs.append(path)
    outputs.extend(save_balance_plots(data_tables["outcome_balance.csv"], fig_dir))
    outputs.extend(save_characteristic_plots(joined_datasets, fig_dir))
    summary = output / "descriptive_statistics_summary.txt"
    write_report(summary, data_tables["outcome_balance.csv"], data_tables["characteristic_descriptives.csv"], data_tables["analysis_feasibility.csv"], checks)
    outputs.append(summary)
    report = output / "validation_report.json"
    report.write_text(json.dumps({
        "model_selection": "with_ignore, respective cohort-specific model_selection tables",
        "cohorts": checks,
        "n_families_characteristics": len(traits),
        "source_files": sorted(str(p) for p in set(input_paths)),
        "notes": ["Original 95 and informative subsets analyzed separately.", "Meliaceae manual exclusion applies only to the informative subsets.", "Pre-exclusion 61/30/52 feature tables are not used.", "No statistical association tests performed.", "Sparse-group flag (<5) is descriptive, not a test-selection rule."],
    }, indent=2), encoding="utf-8")
    outputs.append(report)
    log_run(
        step="analysis", script=Path(__file__),
        params={"run": "association_stage1", "cohorts": ",".join(COHORTS), "filter": FILTER_TAG, "model_selection": "with_ignore", "output_dir": str(output)},
        outputs=[str(p) for p in outputs],
        description="Prepare original-95 and filtered transition-specific ChromEvol association inputs, summary statistics, and descriptive plots.",
        notes="Meliaceae manually excluded from informative subsets but retained in all_95. No statistical association tests.",
        log_relative_path=Path("family_characteristics") / "association_stage1.log",
    )
    print(json.dumps(checks, indent=2))
    print(f"Stage 1 outputs: {output}")
    print(f"Descriptive report: {summary}")
    print(f"Plots: {fig_dir}")


if __name__ == "__main__":
    main()
