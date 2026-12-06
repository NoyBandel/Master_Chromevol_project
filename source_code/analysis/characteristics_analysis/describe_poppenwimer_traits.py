
#!/usr/bin/env python3
"""
Descriptive analysis of assembled Poppenwimer traits.

Analyses:
1. Validate family-level trait summary tables.
2. Describe annuality, woodiness, and joint life forms.
3. Examine within-family trait coverage.
4. Calculate annuality–woodiness Spearman correlations.
5. Identify families with low trait coverage.
6. Diagnose why families were flagged.
7. Calculate worst-case missing-data sensitivity bounds.

The script does not rematch species, modify classifications,
or exclude families.

Run from the ChromEvol project root:

python -m source_code.analysis.characteristics_analysis.describe_poppenwimer_traits
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from source_code.constants import ANALYSIS_DIR
from source_code.logger import log_run


BASE_DIR = (
    ANALYSIS_DIR
    / "family_characteristics"
    / "poppenwimer"
    / "assembled_traits"
)

SUBSETS = ("all_95", "dupl", "gain", "loss")

TRAITS = {
    "life_cycle": "pct_annual_among_known",
    "woodiness": "pct_woody_among_known",
    "joint": "pct_annual_non_woody_among_known",
}

JOINT_COLUMNS = {
    "Annual / non-woody":
        "pct_annual_non_woody_among_known",
    "Annual / woody":
        "pct_annual_woody_among_known",
    "Perennial / non-woody":
        "pct_perennial_non_woody_among_known",
    "Perennial / woody":
        "pct_perennial_woody_among_known",
}


# ------------------------------------------------------------
# 1. Load and validate assembled family summaries
# ------------------------------------------------------------

def load_subset(base, subset):
    folder = base / "subsets" / subset
    frames = {}

    for trait in TRAITS:
        path = folder / f"{trait}_family_summary.csv"

        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run assembly subsets first."
            )

        df = pd.read_csv(path)

        required = {
            "family",
            "n_species",
            "n_known",
            "n_missing",
            "pct_known",
            "pct_missing",
            TRAITS[trait],
        }

        if trait == "life_cycle":
            required |= {"n_annual", "n_perennial"}

        elif trait == "woodiness":
            required |= {"n_woody", "n_non_woody"}

        else:
            required |= set(JOINT_COLUMNS.values())

        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"{path} is missing columns: {sorted(missing)}"
            )

        df["family"] = (
            df["family"]
            .astype(str)
            .str.strip()
            .str.casefold()
        )

        if df["family"].duplicated().any():
            raise ValueError(
                f"Duplicate families in {path}"
            )

        frames[trait] = (
            df.set_index("family").sort_index()
        )

    family_sets = [
        set(df.index)
        for df in frames.values()
    ]

    if not all(
        s == family_sets[0]
        for s in family_sets
    ):
        raise ValueError(
            f"Family lists differ between traits: {subset}"
        )

    return frames


def validate_frames(frames, subset):
    rows = []

    reference_counts = None

    for trait, df in frames.items():
        n_total = df["n_species"].to_numpy(dtype=float)
        n_known = df["n_known"].to_numpy(dtype=float)
        n_missing = df["n_missing"].to_numpy(dtype=float)

        problems = []

        if not np.allclose(
            n_known + n_missing,
            n_total
        ):
            problems.append(
                "n_known + n_missing != n_species"
            )

        if not np.allclose(
            df["pct_known"] + df["pct_missing"],
            100,
            atol=0.001
        ):
            problems.append(
                "Coverage percentages do not sum to 100"
            )

        category_columns = [
            col
            for col in df.columns
            if col.startswith("n_")
            and col not in {
                "n_species",
                "n_matched",
                "n_known",
                "n_missing",
            }
        ]

        if category_columns:
            category_sum = (
                df[category_columns]
                .sum(axis=1)
                .to_numpy(dtype=float)
            )

            if not np.allclose(
                category_sum,
                n_known
            ):
                problems.append(
                    "Category counts do not equal n_known"
                )

        if reference_counts is not None:
            if not np.array_equal(
                reference_counts,
                n_total
            ):
                problems.append(
                    "Species counts differ between traits"
                )

        reference_counts = n_total

        rows.append({
            "subset": subset,
            "trait": trait,
            "n_families": len(df),
            "status": (
                "PASS" if not problems else "FAIL"
            ),
            "issues": "; ".join(problems),
        })

        if problems:
            raise ValueError(
                f"{subset}/{trait}: {'; '.join(problems)}"
            )

    return rows


# ------------------------------------------------------------
# 2. Descriptive statistics
# ------------------------------------------------------------

def describe_feature(frame, trait, column, subset):
    values = pd.to_numeric(
        frame[column],
        errors="coerce"
    ).dropna()

    return {
        "subset": subset,
        "trait": trait,
        "feature": column,
        "families_total": len(frame),
        "families_with_value": len(values),
        "families_missing_value": (
            len(frame) - len(values)
        ),
        "median_pct": values.median(),
        "q1_pct": values.quantile(0.25),
        "q3_pct": values.quantile(0.75),
        "min_pct": values.min(),
        "max_pct": values.max(),
        "mean_pct": values.mean(),
    }


def coverage_summary(frame, trait, subset):
    total = int(frame["n_species"].sum())
    known = int(frame["n_known"].sum())

    coverage = frame["pct_known"].dropna()

    return {
        "subset": subset,
        "trait": trait,
        "n_families": len(frame),
        "n_species": total,
        "n_classified": known,
        "species_weighted_coverage_pct": (
            100 * known / total
            if total else np.nan
        ),
        "median_family_coverage_pct":
            coverage.median(),
        "q1_family_coverage_pct":
            coverage.quantile(0.25),
        "q3_family_coverage_pct":
            coverage.quantile(0.75),
        "min_family_coverage_pct":
            coverage.min(),
        "median_n_classified_per_family":
            frame["n_known"].median(),
    }


def coverage_thresholds(frame, trait, subset):
    rows = []

    for min_n in (1, 5, 10, 20):
        for min_pct in (0, 25, 50, 75, 90):

            eligible = (
                (frame["n_known"] >= min_n)
                & (frame["pct_known"] >= min_pct)
            )

            rows.append({
                "subset": subset,
                "trait": trait,
                "min_classified_species": min_n,
                "min_coverage_pct": min_pct,
                "families_meeting_threshold":
                    int(eligible.sum()),
                "families_total": len(frame),
                "families_pct":
                    100 * eligible.mean(),
            })

    return rows


# ------------------------------------------------------------
# 3. Plots
# ------------------------------------------------------------

def plot_histogram(frame, column, label, path):
    values = pd.to_numeric(
        frame[column],
        errors="coerce"
    ).dropna()

    fig, ax = plt.subplots(figsize=(7, 4.5))

    if not values.empty:
        ax.hist(
            values,
            bins=np.linspace(0, 100, 11),
            edgecolor="white"
        )

    ax.set(
        xlim=(0, 100),
        xlabel=label,
        ylabel="Number of families",
        title=f"{label} (n={len(values)} families)"
    )

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_coverage(frames, path):
    values = [
        frames[trait]["pct_known"]
        .dropna()
        .to_numpy(dtype=float)
        for trait in TRAITS
    ]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.boxplot(
        values,
        tick_labels=[
            "Life cycle",
            "Woodiness",
            "Both traits",
        ],
        showfliers=True
    )

    ax.set(
        ylabel="Species classified per family (%)",
        ylim=(-5, 105),
        title="Within-family trait coverage"
    )

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def spearman_analysis(frames, subset):
    joined = pd.concat(
        [
            frames["life_cycle"][
                "pct_annual_among_known"
            ].rename("annual_pct"),

            frames["woodiness"][
                "pct_woody_among_known"
            ].rename("woody_pct"),
        ],
        axis=1
    ).dropna()

    if (
        len(joined) >= 3
        and joined["annual_pct"].nunique() > 1
        and joined["woody_pct"].nunique() > 1
    ):
        result = spearmanr(
            joined["annual_pct"],
            joined["woody_pct"]
        )

        rho = float(result.statistic)
        p_value = float(result.pvalue)

    else:
        rho = np.nan
        p_value = np.nan

    summary = {
        "subset": subset,
        "n_families": len(joined),
        "spearman_rho": rho,
        "p_value_uncorrected": p_value,
    }

    return joined, summary


def plot_scatter(joined, correlation, path):
    fig, ax = plt.subplots(figsize=(6, 5))

    ax.scatter(
        joined["annual_pct"],
        joined["woody_pct"],
        alpha=0.7
    )

    ax.set(
        xlim=(-3, 103),
        ylim=(-3, 103),
        xlabel="Annual among known (%)",
        ylabel="Woody among known (%)",
        title=f"Life cycle vs. woodiness (n={len(joined)})"
    )

    rho = correlation["spearman_rho"]
    p_value = correlation["p_value_uncorrected"]

    if pd.notna(rho):
        ax.text(
            0.97,
            0.97,
            (
                f"Spearman's ρ = {rho:.3f}\n"
                f"p = {p_value:.2e}"
            ),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=11,
            bbox=dict(
                facecolor="white",
                edgecolor="gray",
                alpha=0.9,
                boxstyle="round,pad=0.4"
            )
        )

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_joint(frames, path):
    frame = frames["joint"]

    labels = list(JOINT_COLUMNS)
    columns = list(JOINT_COLUMNS.values())

    values = [
        frame[column].mean(skipna=True)
        for column in columns
    ]

    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.bar(range(len(labels)), values)

    ax.set_xticks(
        range(len(labels)),
        labels,
        rotation=20,
        ha="right"
    )

    ax.set(
        ylabel="Mean family proportion (%)",
        title="Joint life-form composition",
        ylim=(0, 100)
    )

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ------------------------------------------------------------
# 4. Species-level data for flagged-family diagnostics
# ------------------------------------------------------------

def find_column(df, candidates):
    """Locate a column regardless of capitalization."""
    columns = {
        str(c).casefold(): c
        for c in df.columns
    }

    for candidate in candidates:
        found = columns.get(candidate.casefold())

        if found is not None:
            return found

    return None


def load_species_matches(base):
    """
    Load the original species matching table.

    Subset membership is determined from the family-level
    summaries, so subset-specific species files are not needed.
    """
    path = base / "species_trait_matches.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing species-level match table: {path}"
        )

    df = pd.read_csv(path)

    family_col = find_column(
        df, ["family"]
    )

    species_col = find_column(
        df, [
            "species",
            "species_name",
            "chrom_species",
            "chrom_species_name",
        ]
    )

    life_col = find_column(
        df, [
            "LifeCycle",
            "life_cycle",
            "lifecycle",
        ]
    )

    woody_col = find_column(
        df, [
            "Woodiness",
            "woodiness",
        ]
    )

    match_col = find_column(
        df, [
            "matched_name",
            "matched",
            "is_matched",
            "exact_match",
            "match_status",
        ]
    )

    required_columns = {
        "family": family_col,
        "species": species_col,
        "life_cycle": life_col,
        "woodiness": woody_col,
        "match": match_col,
    }

    missing = [
        name
        for name, column in required_columns.items()
        if column is None
    ]

    if missing:
        raise ValueError(
            "Cannot identify required species-level "
            f"columns: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    df = df.rename(
        columns={
            family_col: "family",
            species_col: "species",
            life_col: "life_cycle",
            woody_col: "woodiness",
            match_col: "match_value",
        }
    )

    df["family"] = (
        df["family"]
        .astype(str)
        .str.strip()
        .str.casefold()
    )

    # A match field can be Boolean, a status indicator,
    # or the matched Poppenwimer species name.

    match_values = df["match_value"]

    normalized = (
        match_values
        .astype("string")
        .str.strip()
        .str.casefold()
    )

    if (
        pd.api.types.is_bool_dtype(match_values)
        or normalized.dropna().isin(
            {
                "true", "false",
                "1", "0",
                "yes", "no",
            }
        ).all()
    ):
        df["is_matched"] = normalized.isin(
            {"true", "1", "yes"}
        )

    elif normalized.dropna().isin(
        {
            "matched",
            "unmatched",
            "exact",
            "exact_match",
            "no_match",
        }
    ).all():
        df["is_matched"] = normalized.isin(
            {"matched", "exact", "exact_match"}
        )

    else:
        # For matched_name, populated values indicate
        # the name matched in the Poppenwimer database.
        df["is_matched"] = (
            normalized.notna()
            & ~normalized.isin(
                {"", "nan", "none", "null", "unmatched"}
            )
        )

    for column in ("life_cycle", "woodiness"):
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

        df.loc[
            df[column].str.casefold().isin(
                {"", "na", "nan", "none", "null", "unknown"}
            ).fillna(False),
            column
        ] = pd.NA

    if df["species"].isna().any():
        raise ValueError(
            "Species match table contains missing species names"
        )

    return df


# ------------------------------------------------------------
# 5. Identify and diagnose flagged families
# ------------------------------------------------------------

def create_coverage_table(frames):
    rows = []

    for family in frames["life_cycle"].index:
        row = {
            "family": family,
            "n_species": int(
                frames["life_cycle"].loc[
                    family, "n_species"
                ]
            ),
        }

        for trait in TRAITS:
            entry = frames[trait].loc[family]

            row[f"{trait}_n_known"] = int(
                entry["n_known"]
            )

            row[f"{trait}_pct_known"] = float(
                entry["pct_known"]
            )

        rows.append(row)

    return pd.DataFrame(rows)


def flag_families(coverage, min_pct, min_n):
    reasons = []

    for _, row in coverage.iterrows():
        flags = []

        for trait in TRAITS:
            pct = row[f"{trait}_pct_known"]
            n_known = row[f"{trait}_n_known"]

            if pct < min_pct:
                flags.append(
                    f"{trait}: coverage {pct:.1f}% "
                    f"< {min_pct:g}%"
                )

            if n_known < min_n:
                flags.append(
                    f"{trait}: {n_known} classified "
                    f"species < {min_n}"
                )

        reasons.append("; ".join(flags))

    result = coverage.copy()
    result["flag_reasons"] = reasons

    return result.loc[
        result["flag_reasons"] != ""
    ].copy()


def audit_flagged_families(
    frames,
    flagged,
    species_matches,
    subset
):
    """
    Examine matching, trait missingness, and worst-case
    sensitivity of family-level annuality and woodiness.

    No families are excluded.

    Worst-case bounds are NOT confidence intervals.
    """
    rows = []
    species_rows = []

    for _, flag in flagged.iterrows():
        family = flag["family"]

        sub = species_matches.loc[
            species_matches["family"] == family
        ].copy()

        total = int(
            frames["life_cycle"].loc[
                family, "n_species"
            ]
        )

        if len(sub) != total:
            raise ValueError(
                f"{subset}/{family}: "
                f"expected {total} species, "
                f"found {len(sub)} in species match table"
            )

        matched = int(sub["is_matched"].sum())
        unmatched = total - matched

        row = {
            "subset": subset,
            "family": family,
            "flag_reasons": flag["flag_reasons"],
            "n_species": total,
            "n_exact_matched": matched,
            "n_unmatched": unmatched,
            "pct_exact_matched": (
                100 * matched / total
                if total else np.nan
            ),
        }

        masks = {
            "life_cycle": sub["life_cycle"].notna(),
            "woodiness": sub["woodiness"].notna(),
            "joint": (
                sub["life_cycle"].notna()
                & sub["woodiness"].notna()
            ),
        }

        for trait in TRAITS:
            entry = frames[trait].loc[family]

            n_known = int(entry["n_known"])
            n_missing = int(entry["n_missing"])

            known_mask = masks[trait]

            actual_known = int(known_mask.sum())

            if actual_known != n_known:
                raise ValueError(
                    f"{subset}/{family}/{trait}: "
                    f"summary n_known={n_known}, "
                    f"species-level n_known={actual_known}"
                )

            if (known_mask & ~sub["is_matched"]).any():
                raise ValueError(
                    f"{subset}/{family}/{trait}: "
                    "classified species marked unmatched"
                )

            matched_without_trait = int(
                (
                    sub["is_matched"]
                    & ~known_mask
                ).sum()
            )

            if (
                matched_without_trait + unmatched
                != n_missing
            ):
                raise ValueError(
                    f"{subset}/{family}/{trait}: "
                    "missingness counts do not reconcile"
                )

            row[f"{trait}_n_known"] = n_known
            row[f"{trait}_n_missing"] = n_missing
            row[f"{trait}_pct_known"] = float(
                entry["pct_known"]
            )
            row[
                f"{trait}_n_matched_without_trait"
            ] = matched_without_trait

            row[f"{trait}_n_unmatched"] = unmatched

            # Extreme bounds for binary traits.
            if trait in ("life_cycle", "woodiness"):

                positive_column = (
                    "n_annual"
                    if trait == "life_cycle"
                    else "n_woody"
                )

                positive = int(
                    entry[positive_column]
                )

                observed = (
                    100 * positive / n_known
                    if n_known else np.nan
                )

                # All missing species are negative.
                lower = (
                    100 * positive / total
                    if total else np.nan
                )

                # All missing species are positive.
                upper = (
                    100 * (positive + n_missing) / total
                    if total else np.nan
                )

                row[
                    f"{trait}_observed_pct_among_known"
                ] = observed

                row[
                    f"{trait}_min_pct_if_missing_negative"
                ] = lower

                row[
                    f"{trait}_max_pct_if_missing_positive"
                ] = upper

                row[
                    f"{trait}_worst_case_bound_width_pp"
                ] = upper - lower

                row[
                    f"{trait}_one_species_effect_pp"
                ] = (
                    100 / n_known
                    if n_known else np.nan
                )

        rows.append(row)

        sub["subset"] = subset

        sub["life_cycle_known"] = masks["life_cycle"]
        sub["woodiness_known"] = masks["woodiness"]
        sub["both_known"] = masks["joint"]

        species_rows.append(
            sub[
                [
                    "subset",
                    "family",
                    "species",
                    "is_matched",
                    "life_cycle",
                    "woodiness",
                    "life_cycle_known",
                    "woodiness_known",
                    "both_known",
                ]
            ]
        )

    diagnostic_columns = [
        "subset",
        "family",
        "flag_reasons",
        "n_species",
        "n_exact_matched",
        "n_unmatched",
        "pct_exact_matched",
    ]

    for trait in TRAITS:
        diagnostic_columns.extend([
            f"{trait}_n_known",
            f"{trait}_n_missing",
            f"{trait}_pct_known",
            f"{trait}_n_matched_without_trait",
            f"{trait}_n_unmatched",
        ])

        if trait != "joint":
            diagnostic_columns.extend([
                f"{trait}_observed_pct_among_known",
                f"{trait}_min_pct_if_missing_negative",
                f"{trait}_max_pct_if_missing_positive",
                f"{trait}_worst_case_bound_width_pp",
                f"{trait}_one_species_effect_pp",
            ])

    diagnostics = pd.DataFrame(
        rows,
        columns=diagnostic_columns
    )

    species_columns = [
        "subset",
        "family",
        "species",
        "is_matched",
        "life_cycle",
        "woodiness",
        "life_cycle_known",
        "woodiness_known",
        "both_known",
    ]

    species_output = (
        pd.concat(species_rows, ignore_index=True)
        if species_rows
        else pd.DataFrame(columns=species_columns)
    )

    return diagnostics, species_output


# ------------------------------------------------------------
# 6. Human-readable report
# ------------------------------------------------------------

def write_report(
    subset,
    frames,
    descriptions,
    correlation,
    diagnostics,
    output_path
):
    report = [
        f"Poppenwimer descriptive traits — {subset}",
        f"Families: {len(frames['life_cycle'])}",
        "",
        "TRAIT COVERAGE",
    ]

    for trait in TRAITS:
        summary = coverage_summary(
            frames[trait],
            trait,
            subset
        )

        report.append(
            f"{trait}: "
            f"{summary['n_classified']}/"
            f"{summary['n_species']} "
            f"({summary['species_weighted_coverage_pct']:.2f}%), "
            f"median family coverage "
            f"{summary['median_family_coverage_pct']:.2f}%"
        )

    report.extend([
        "",
        "TRAIT DISTRIBUTIONS",
    ])

    for row in descriptions:
        report.append(
            f"{row['feature']}: "
            f"n={row['families_with_value']}, "
            f"median={row['median_pct']:.2f}, "
            f"IQR={row['q1_pct']:.2f}–"
            f"{row['q3_pct']:.2f}, "
            f"range={row['min_pct']:.2f}–"
            f"{row['max_pct']:.2f}"
        )

    report.extend([
        "",
        "ANNUALITY VS. WOODINESS",
        f"n={correlation['n_families']}",
        f"Spearman rho={correlation['spearman_rho']:.3f}",
        (
            "Uncorrected p="
            f"{correlation['p_value_uncorrected']:.3g}"
        ),
        "",
        "FLAGGED-FAMILY DIAGNOSTICS",
        f"Flagged families: {len(diagnostics)}",
    ])

    if diagnostics.empty:
        report.append(
            "No families flagged at the selected thresholds."
        )

    for _, row in diagnostics.iterrows():
        report.extend([
            "",
            f"Family: {row['family']}",
            f"  Reasons: {row['flag_reasons']}",
            f"  Total species: {row['n_species']}",
            f"  Matched: {row['n_exact_matched']}",
            f"  Unmatched: {row['n_unmatched']}",
        ])

        for trait in TRAITS:
            report.append(
                f"  {trait}: "
                f"{row[f'{trait}_n_known']} classified, "
                f"{row[f'{trait}_n_matched_without_trait']} "
                "matched but unclassified"
            )

        for trait, label in (
            ("life_cycle", "Annuality"),
            ("woodiness", "Woodiness"),
        ):
            report.append(
                f"  {label}: "
                f"observed="
                f"{row[f'{trait}_observed_pct_among_known']:.1f}%; "
                "worst-case bounds="
                f"{row[f'{trait}_min_pct_if_missing_negative']:.1f}"
                "–"
                f"{row[f'{trait}_max_pct_if_missing_positive']:.1f}%"
            )

    report.extend([
        "",
        "INTERPRETATION NOTES",
        "1. No families were excluded.",
        "2. Missing-data bounds assume every missing "
        "species belongs to either extreme category.",
        "3. Bounds are not confidence intervals.",
        "4. Wide bounds indicate sensitivity to "
        "missing classifications, not proven bias.",
        "5. Species matching and classification "
        "remain unchanged.",
        "6. Transition-specific family subsets overlap.",
    ])

    text = "\n".join(report) + "\n"

    output_path.write_text(text, encoding="utf-8")

    print(text)


# ------------------------------------------------------------
# 7. Main workflow
# ------------------------------------------------------------

def run(args):
    base = args.assembled_dir
    output = args.out

    if not base.exists():
        raise FileNotFoundError(base)

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    species_matches = load_species_matches(base)

    all_descriptions = []
    all_coverage = []
    all_thresholds = []
    all_correlations = []
    all_validations = []
    all_diagnostics = []

    output_paths = []

    for subset in args.subsets:
        print(f"\nAnalyzing subset: {subset}")

        frames = load_subset(base, subset)

        folder = output / subset
        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        validations = validate_frames(
            frames,
            subset
        )

        all_validations.extend(validations)

        descriptions = []

        for trait, primary_column in TRAITS.items():
            frame = frames[trait]

            columns = (
                list(JOINT_COLUMNS.values())
                if trait == "joint"
                else [primary_column]
            )

            for column in columns:
                descriptions.append(
                    describe_feature(
                        frame,
                        trait,
                        column,
                        subset
                    )
                )

            all_coverage.append(
                coverage_summary(
                    frame,
                    trait,
                    subset
                )
            )

            all_thresholds.extend(
                coverage_thresholds(
                    frame,
                    trait,
                    subset
                )
            )

            figure = (
                folder / f"distribution_{trait}.png"
            )

            plot_histogram(
                frame,
                primary_column,
                primary_column.replace(
                    "_among_known", ""
                ).replace("pct_", "").replace("_", " ").title()
                + " (%)",
                figure
            )

            output_paths.append(figure)

        all_descriptions.extend(descriptions)

        # Family coverage table
        coverage = create_coverage_table(frames)

        coverage_file = (
            folder / "family_coverage.csv"
        )

        coverage.to_csv(
            coverage_file,
            index=False
        )

        output_paths.append(coverage_file)

        # Identify low-coverage families
        flagged = flag_families(
            coverage,
            args.flag_below_pct,
            args.flag_below_n
        )

        flagged_file = (
            folder / "flagged_low_coverage_families.csv"
        )

        flagged.to_csv(
            flagged_file,
            index=False
        )

        output_paths.append(flagged_file)

        # Detailed audit
        diagnostics, flagged_species = (
            audit_flagged_families(
                frames,
                flagged,
                species_matches,
                subset
            )
        )

        diagnostic_file = (
            folder / "flagged_family_diagnostics.csv"
        )

        species_file = (
            folder / "flagged_family_species.csv"
        )

        diagnostics.to_csv(
            diagnostic_file,
            index=False
        )

        flagged_species.to_csv(
            species_file,
            index=False
        )

        all_diagnostics.extend(
            diagnostics.to_dict("records")
        )

        output_paths.extend([
            diagnostic_file,
            species_file,
        ])

        # Correlations and figures
        joined, correlation = spearman_analysis(
            frames,
            subset
        )

        all_correlations.append(correlation)

        scatter_file = (
            folder / "annual_vs_woody.png"
        )

        joint_file = (
            folder / "joint_composition.png"
        )

        coverage_plot = (
            folder / "within_family_coverage.png"
        )

        plot_scatter(
            joined,
            correlation,
            scatter_file
        )

        plot_joint(
            frames,
            joint_file
        )

        plot_coverage(
            frames,
            coverage_plot
        )

        output_paths.extend([
            scatter_file,
            joint_file,
            coverage_plot,
        ])

        # Human-readable summary
        report_file = (
            folder / "descriptive_report.txt"
        )

        write_report(
            subset,
            frames,
            descriptions,
            correlation,
            diagnostics,
            report_file
        )

        output_paths.append(report_file)

    # Combined cross-subset outputs
    combined_outputs = {
        "feature_descriptive_statistics.csv":
            all_descriptions,
        "trait_coverage_by_subset.csv":
            all_coverage,
        "coverage_threshold_sensitivity.csv":
            all_thresholds,
        "annual_woodiness_correlations.csv":
            all_correlations,
        "summary_validation.csv":
            all_validations,
        "flagged_family_diagnostics_all_subsets.csv":
            all_diagnostics,
    }

    for filename, data in combined_outputs.items():
        path = output / filename

        pd.DataFrame(data).to_csv(
            path,
            index=False
        )

        output_paths.append(path)

    log_run(
        step="analysis",
        script=Path(__file__),
        params={
            "run": "descriptive",
            "assembled_dir": str(base),
            "subsets": ",".join(args.subsets),
            "flag_below_pct": args.flag_below_pct,
            "flag_below_n": args.flag_below_n,
        },
        outputs=[
            str(path)
            for path in output_paths
        ],
        description=(
            "Descriptive analysis of Poppenwimer "
            "traits, including coverage, correlations, "
            "and flagged-family diagnostics."
        ),
        log_relative_path=Path(
            "family_characteristics/"
            "poppenwimer_descriptive_analysis.log"
        )
    )

    print(
        f"\nSaved descriptive analyses to: {output}"
    )


# ------------------------------------------------------------
# 8. Command-line arguments
# ------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--assembled-dir",
        type=Path,
        default=BASE_DIR
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=BASE_DIR / "descriptive_analysis"
    )

    parser.add_argument(
        "--subsets",
        nargs="+",
        choices=SUBSETS,
        default=list(SUBSETS)
    )

    parser.add_argument(
        "--flag-below-pct",
        type=float,
        default=50,
        help="Flag coverage below this percentage"
    )

    parser.add_argument(
        "--flag-below-n",
        type=int,
        default=10,
        help="Flag fewer than this many classified species"
    )

    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
