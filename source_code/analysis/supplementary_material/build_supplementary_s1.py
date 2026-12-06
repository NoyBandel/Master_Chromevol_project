"""Generate Supplementary Material S1: observed dataset characteristics."""

import argparse
from pathlib import Path
from statistics import mean, median, pstdev

import numpy as np
import pandas as pd
from Bio import SeqIO


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_INPUT = PROJECT_ROOT / "input_data"
DEFAULT_OUTPUT = PROJECT_ROOT / "analysis/supplementary_material"


COLUMN_DEFINITIONS = {
    "Family": (
        "Angiosperm family included in the analyzed dataset."
    ),
    "Number of species": (
        "Number of species with chromosome-count data "
        "represented in the analyzed phylogeny."
    ),
    "Minimum chromosome number": (
        "Minimum observed haploid chromosome number."
    ),
    "Maximum chromosome number": (
        "Maximum observed haploid chromosome number."
    ),
    "Chromosome-number range": (
        "Maximum minus minimum observed haploid chromosome number."
    ),
    "Mean chromosome number": (
        "Arithmetic mean of observed haploid chromosome numbers."
    ),
    "Median chromosome number": (
        "Median of observed haploid chromosome numbers."
    ),
    "Chromosome-number SD": (
        "Population standard deviation of observed haploid "
        "chromosome numbers, calculated using denominator N."
    ),
    "Distinct chromosome numbers": (
        "Number of distinct observed haploid chromosome numbers."
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT
    )

    return parser.parse_args()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build_family_table(input_dir):

    families = (
        input_dir / "families_for_analysis.txt"
    ).read_text().split()

    metadata = pd.read_csv(
        input_dir / "families_for_analysis_metadata.csv"
    )

    require(
        len(families) == len(set(families)),
        "Duplicate families in analysis list."
    )

    require(
        metadata.family_name.is_unique,
        "Duplicate families in metadata."
    )

    require(
        set(metadata.family_name) == set(families),
        "Metadata and analysis family list differ."
    )

    metadata = metadata.set_index("family_name")

    rows = []
    all_species = set()

    for family in sorted(families):

        fasta_path = (
            input_dir
            / "families_chrom_input"
            / family
            / "counts.fasta"
        )

        records = list(
            SeqIO.parse(fasta_path, "fasta")
        )

        species = [
            " ".join(
                r.description.lower()
                .replace("_", " ").split()
            )
            for r in records
        ]

        counts = []

        for record in records:
            value = float(str(record.seq))

            require(
                value.is_integer() and value > 0,
                f"{family}: Invalid chromosome count."
            )

            counts.append(int(value))

        require(
            len(species) == len(set(species)),
            f"{family}: Duplicate species."
        )

        require(
            not all_species.intersection(species),
            f"{family}: Species shared with another family."
        )

        all_species.update(species)

        require(
            len(counts) >= 50,
            f"{family}: Fewer than 50 species."
        )

        row = metadata.loc[family]

        expected = {
            "family_size": len(counts),
            "min_chrom": min(counts),
            "max_chrom": max(counts),
            "diff_chrom": max(counts) - min(counts),
            "std_chrom": pstdev(counts),
        }

        for column, value in expected.items():

            require(
                np.isclose(
                    row[column],
                    value,
                    rtol=1e-8,
                    atol=1e-8
                ),
                f"{family}: Metadata mismatch in {column}."
            )

        rows.append({
            "Family": family.capitalize(),
            "Number of species": len(counts),
            "Minimum chromosome number": min(counts),
            "Maximum chromosome number": max(counts),
            "Chromosome-number range": (
                max(counts) - min(counts)
            ),
            "Mean chromosome number": mean(counts),
            "Median chromosome number": median(counts),
            "Chromosome-number SD": pstdev(counts),
            "Distinct chromosome numbers": len(set(counts)),
        })

    return pd.DataFrame(rows)


def build_descriptive_table(families):

    numeric = families.drop(columns="Family")

    summary = numeric.agg([
        "count",
        "mean",
        "median",
        "std",
        "min",
        "max"
    ]).T.reset_index()

    summary.columns = [
        "Variable",
        "Number of families",
        "Mean",
        "Median",
        "SD",
        "Minimum",
        "Maximum"
    ]

    summary["Number of families"] = (
        summary["Number of families"].astype(int)
    )

    return summary


def build_definitions_table():

    rows = [
        {"Column": name, "Definition": definition}
        for name, definition in COLUMN_DEFINITIONS.items()
    ]

    rows.extend([
        {
            "Column": "Across-family descriptive statistics",
            "Definition": (
                "Each analyzed family receives equal weight. "
                "SD across families is the sample standard "
                "deviation, using denominator N-1."
            )
        },
        {
            "Column": "Data source",
            "Definition": (
                "families_for_analysis.txt, "
                "families_for_analysis_metadata.csv, "
                "and family-specific counts.fasta files."
            )
        }
    ])

    return pd.DataFrame(rows)


def validate_current_dataset(df):

    sizes = df["Number of species"]
    ranges = df["Chromosome-number range"]

    checks = {
        "Number of families": (
            len(df), 90
        ),
        "Total species": (
            sizes.sum(), 20276
        ),
        "Mean family size": (
            round(sizes.mean(), 2), 225.29
        ),
        "Median family size": (
            sizes.median(), 135.5
        ),
        "Minimum family size": (
            sizes.min(), 51
        ),
        "Maximum family size": (
            sizes.max(), 1156
        ),
        "Minimum chromosome number": (
            df["Minimum chromosome number"].min(), 3
        ),
        "Maximum chromosome number": (
            df["Maximum chromosome number"].max(), 204
        ),
        "Mean chromosome-number range": (
            round(ranges.mean(), 2), 55.71
        ),
        "Median chromosome-number range": (
            ranges.median(), 44
        ),
    }

    print("\nMANUSCRIPT VALIDATION")
    print("=" * 65)

    for label, (actual, expected) in checks.items():

        require(
            np.isclose(actual, expected),
            f"{label}: expected {expected}, found {actual}"
        )

        print(f"PASS: {label}: {actual}")


def main():

    args = parse_args()

    families = build_family_table(args.input_dir)
    descriptive = build_descriptive_table(families)
    definitions = build_definitions_table()

    validate_current_dataset(families)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    families.to_csv(
        args.output_dir / "S1_family_characteristics.csv",
        index=False
    )

    descriptive.to_csv(
        args.output_dir / "S1_descriptive_statistics.csv",
        index=False
    )

    definitions.to_csv(
        args.output_dir / "S1_column_definitions.csv",
        index=False
    )

    workbook = (
        args.output_dir / "Supplementary_Material_S1.xlsx"
    )

    with pd.ExcelWriter(
        workbook,
        engine="openpyxl"
    ) as writer:

        sheets = {
            "Family characteristics": families,
            "Descriptive statistics": descriptive,
            "Column definitions": definitions,
        }

        for name, table in sheets.items():

            table.to_excel(
                writer,
                sheet_name=name,
                index=False
            )

            ws = writer.sheets[name]

            ws.freeze_panes = "B2"
            ws.auto_filter.ref = ws.dimensions

            from openpyxl.styles import (
                Font, PatternFill, Alignment
            )
            from openpyxl.utils import get_column_letter

            for cell in ws[1]:
                cell.font = Font(
                    bold=True,
                    color="FFFFFF"
                )
                cell.fill = PatternFill(
                    "solid",
                    fgColor="274C65"
                )
                cell.alignment = Alignment(
                    vertical="center",
                    wrap_text=True
                )

            ws.row_dimensions[1].height = 42

            for i, column in enumerate(
                table.columns, start=1
            ):
                width = max(
                    len(column),
                    table[column].astype(str).str.len().max()
                )

                ws.column_dimensions[
                    get_column_letter(i)
                ].width = min(width + 3, 38)

            if name == "Column definitions":

                ws.column_dimensions["A"].width = 40
                ws.column_dimensions["B"].width = 100

                for row in ws.iter_rows(min_row=2):
                    row[1].alignment = Alignment(
                        wrap_text=True,
                        vertical="top"
                    )
                    ws.row_dimensions[row[0].row].height = 42

            else:

                for row in ws.iter_rows(min_row=2):
                    for cell in row:
                        if isinstance(cell.value, float):
                            cell.number_format = "0.00"

    print("\nSUCCESS: Supplementary Material S1 generated.")
    print(f"Families: {len(families)}")
    print(f"Total species: {families['Number of species'].sum()}")
    print(f"Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
