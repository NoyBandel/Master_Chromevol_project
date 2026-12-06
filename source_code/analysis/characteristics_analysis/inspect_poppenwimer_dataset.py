#!/usr/bin/env python3
"""Inspect Poppenwimer et al. (2023) data and ChromEvol species inputs.

Run from the ChromEvol project root:
    python -m source_code.analysis.characteristics_analysis.inspect_poppenwimer_life_form_dataset general
    python -m source_code.analysis.characteristics_analysis.inspect_poppenwimer_life_form_dataset inspect-input
    python -m source_code.analysis.characteristics_analysis.inspect_poppenwimer_life_form_dataset assemble --families-file path/to/families.txt

Modes:
    general       Download Figshare collection 6176239; preview tabular files.
    inspect-input Audit family species in FASTA files and tree.nwk.
    assemble      Match counts.fasta species to Poppenwimer and export species/family traits.
    compare       Alias for assemble.
    subsets       Export selected-family summaries from an existing assembly (no FASTAs).
"""

import argparse
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
import requests

from source_code.constants import ANALYSIS_DIR, DATABASE_INPUT_DIR
from source_code.logger import log_run

API = "https://api.figshare.com/v2"
COLLECTION_ID = 6176239
DEFAULT_OUT = ANALYSIS_DIR / "family_characteristics" / "poppenwimer"
LOG_PATH = Path("family_characteristics/poppenwimer_inspection.log")
TABLE_SUFFIXES = {".csv", ".tsv", ".txt", ".xlsx", ".xls"}
DOWNLOAD_SUFFIXES = TABLE_SUFFIXES | {".zip"}
PREVIEW_ROWS = 10


def save_text(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def normalize_name(name):
    """Normalize whitespace, case, and underscores; do not resolve synonyms."""
    return " ".join(str(name).replace("_", " ").casefold().split())


def read_fasta(path):
    """Return all FASTA (species, value) records, retaining duplicates."""
    records, species, sequence = [], None, []
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if species is not None:
                    records.append((normalize_name(species), "".join(sequence)))
                species, sequence = line[1:].strip(), []
                if not species:
                    raise ValueError(f"Empty FASTA header in {path}")
            else:
                if species is None:
                    raise ValueError(f"FASTA content before first header in {path}")
                sequence.append(line)
    if species is not None:
        records.append((normalize_name(species), "".join(sequence)))
    return records


def read_tree_tips(path):
    """Read Newick tips with Biopython, without altering the tree."""
    from Bio import Phylo
    return [normalize_name(t.name) for t in Phylo.read(path, "newick").get_terminals() if t.name]


def read_families(path):
    names = [normalize_name(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if not names:
        raise ValueError(f"No family names found in {path}")
    return list(dict.fromkeys(names))


def log_success(mode, args, outputs, description):
    log_run(step="analysis", script=Path(__file__),
            params={"run": mode, **{k: str(v) for k, v in vars(args).items() if k != "run"}},
            outputs=[str(path) for path in outputs], description=description,
            log_relative_path=LOG_PATH)


# ============================================================
# Mode 1: Download and inspect Poppenwimer data
# ============================================================

def get_json(session, url, params=None):
    response = session.get(url, params=params, timeout=90)
    response.raise_for_status()
    return response.json()


def collection_articles(session):
    articles, page = [], 1
    while True:
        batch = get_json(session, f"{API}/collections/{COLLECTION_ID}/articles",
                         {"page": page, "page_size": 100})
        articles.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return articles


def file_inventory(session, articles):
    records = []
    for article in articles:
        metadata = get_json(session, f"{API}/articles/{article['id']}")
        for item in metadata.get("files", []):
            records.append({"article_id": article["id"], "article_title": metadata.get("title", ""),
                            "file_id": item["id"], "file_name": item["name"],
                            "size_bytes": item.get("size", 0),
                            "size_mb": round(item.get("size", 0) / 1048576, 2),
                            "download_url": item["download_url"]})
    return pd.DataFrame(records, columns=["article_id", "article_title", "file_id", "file_name",
                                          "size_bytes", "size_mb", "download_url"])


def download_file(session, url, destination, expected_size):
    if destination.is_file() and destination.stat().st_size == expected_size:
        return
    temporary = destination.with_name(destination.name + ".part")
    try:
        with session.get(url, stream=True, timeout=180) as response:
            response.raise_for_status()
            with temporary.open("wb") as target:
                for chunk in response.iter_content(chunk_size=1048576):
                    if chunk:
                        target.write(chunk)
        if expected_size and temporary.stat().st_size != expected_size:
            raise IOError(f"Incomplete download: {destination.name}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def read_table_previews(source, suffix):
    if suffix in {".xlsx", ".xls"}:
        excel = pd.ExcelFile(source)
        return [(sheet, pd.read_excel(excel, sheet_name=sheet, nrows=PREVIEW_ROWS))
                for sheet in excel.sheet_names]
    if suffix == ".tsv":
        return [("", pd.read_csv(source, sep="\t", nrows=PREVIEW_ROWS))]
    return [("", pd.read_csv(source, sep=None, engine="python", nrows=PREVIEW_ROWS))]


def inspect_table(source, label, suffix, report, lines):
    try:
        for sheet, frame in read_table_previews(source, suffix):
            heading = label + (f" | sheet: {sheet}" if sheet else "")
            message = (f"\n=== {heading} ===\n"
                       f"Preview rows: {len(frame)}; columns: {len(frame.columns)}\n"
                       f"Column names: {list(frame.columns)}\n"
                       f"Sample-inferred types:\n{frame.dtypes.to_string()}\n"
                       f"First {PREVIEW_ROWS} rows:\n{frame.to_string(index=False)}\n")
            print(message)
            lines.append(message)
            report.append({"file": label, "sheet": sheet, "status": "previewed",
                           "n_preview_rows": len(frame), "n_columns": len(frame.columns),
                           "columns": "; ".join(map(str, frame.columns)), "error": ""})
    except Exception as exc:
        message = f"Inspection failed: {label}: {type(exc).__name__}: {exc}"
        print(message)
        lines.append(message)
        report.append({"file": label, "status": "error", "error": str(exc)})


def inspect_download(path, label, report, lines, max_zip_member_mb):
    if path.suffix.lower() != ".zip":
        inspect_table(path, label, path.suffix.lower(), report, lines)
        return
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            suffix = Path(member.filename).suffix.lower()
            if member.is_dir() or suffix not in TABLE_SUFFIXES:
                continue
            member_label = f"{label}::{member.filename}"
            if member.file_size > max_zip_member_mb * 1048576:
                report.append({"file": member_label, "status": "skipped_size"})
                continue
            with archive.open(member) as stream:
                source = io.BytesIO(stream.read()) if suffix in {".xls", ".xlsx"} else stream
                inspect_table(source, member_label, suffix, report, lines)


def run_general(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    outputs = []
    lines = ["Poppenwimer et al. (2023) — Figshare inspection", "=" * 64]
    report = []
    with requests.Session() as session:
        articles = collection_articles(session)
        articles_path = out / "collection_articles.json"
        save_text(articles_path, [json.dumps(articles, indent=2)])
        outputs.append(articles_path)
        inventory = file_inventory(session, articles)
        inventory_path = out / "file_inventory.csv"
        inventory.to_csv(inventory_path, index=False)
        outputs.append(inventory_path)
        inventory_text = inventory[["article_id", "file_name", "size_mb"]].to_string(index=False)
        print("\n=== FILE INVENTORY ===\n" + inventory_text)
        lines.extend(["\n=== FILE INVENTORY ===", inventory_text])

        for item in inventory.to_dict("records"):
            name = item["file_name"]
            suffix = Path(name).suffix.lower()
            if suffix not in DOWNLOAD_SUFFIXES:
                continue
            if item["size_bytes"] > args.max_mb * 1048576:
                report.append({"file": name, "status": "skipped_size"})
                continue
            safe_name = re.sub(r"[^\w.\-]", "_", Path(name).name)
            destination = out / f"{item['file_id']}_{safe_name}"
            try:
                download_file(session, item["download_url"], destination, item["size_bytes"])
                outputs.append(destination)
                inspect_download(destination, name, report, lines, args.max_zip_member_mb)
            except (requests.RequestException, OSError, zipfile.BadZipFile) as exc:
                message = f"Download/inspection failed: {name}: {exc}"
                print(message)
                lines.append(message)
                report.append({"file": name, "status": "error", "error": str(exc)})

    index_path = out / "table_preview_index.csv"
    pd.DataFrame(report, columns=["file", "sheet", "status", "n_preview_rows",
                                  "n_columns", "columns", "error"]).to_csv(index_path, index=False)
    summary_path = out / "inspection_summary.txt"
    save_text(summary_path, lines)
    outputs.extend([index_path, summary_path])
    log_success("general", args, outputs, "Downloaded and previewed Poppenwimer Figshare tables")
    print(f"\nGeneral inspection saved to: {out}")


# ============================================================
# Mode 2: Inspect ChromEvol family species inputs
# ============================================================

def inspect_family(family_dir):
    family = family_dir.name
    filenames = {"counts": "counts.fasta", "chrom_counts": "chrom_counts.fasta",
                 "lifeform": "lifeform.fasta"}
    records, problems = {}, []
    for label, filename in filenames.items():
        path = family_dir / filename
        if path.is_file():
            records[label] = read_fasta(path)
        else:
            records[label] = []
            problems.append(f"Missing {filename}")

    tree_path = family_dir / "tree.nwk"
    if tree_path.is_file():
        tree_tips = read_tree_tips(tree_path)
    else:
        tree_tips = []
        problems.append("Missing tree.nwk")

    names = {label: [species for species, _ in rows] for label, rows in records.items()}
    names["tree"] = tree_tips
    sets = {label: set(values) for label, values in names.items()}
    life_values = {}
    for species, code in records["lifeform"]:
        life_values.setdefault(species, set()).add(code)

    all_species = sorted(set().union(*sets.values()))
    species_rows = [{"family": family, "species": species,
                     "in_counts": species in sets["counts"],
                     "in_chrom_counts": species in sets["chrom_counts"],
                     "in_lifeform": species in sets["lifeform"],
                     "in_tree": species in sets["tree"],
                     "lifeform_code": ";".join(sorted(life_values.get(species, []))),
                     "conflicting_lifeform_codes": len(life_values.get(species, [])) > 1}
                    for species in all_species]

    summary = {"family": family, "n_species_union": len(all_species)}
    for label in ("counts", "chrom_counts", "lifeform", "tree"):
        summary[f"n_{label}"] = len(sets[label])
        summary[f"n_duplicate_{label}"] = len(names[label]) - len(sets[label])
    summary.update({
        "n_counts_without_lifeform": len(sets["counts"] - sets["lifeform"]),
        "n_lifeform_without_counts": len(sets["lifeform"] - sets["counts"]),
        "n_counts_without_tree": len(sets["counts"] - sets["tree"]),
        "n_tree_without_counts": len(sets["tree"] - sets["counts"]),
        "n_conflicting_lifeform_codes": sum(len(codes) > 1 for codes in life_values.values()),
        "issues": "; ".join(problems),
    })
    return summary, species_rows, Counter(code for _, code in records["lifeform"])


def run_inspect_input(args):
    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"ChromEvol family directory not found: {args.input_dir}")
    if args.families_file:
        families = read_families(args.families_file)
        family_dirs = [args.input_dir / family for family in families]
        missing = [str(directory) for directory in family_dirs if not directory.is_dir()]
        if missing:
            raise FileNotFoundError(f"Missing family directories: {missing}")
    else:
        family_dirs = sorted(path for path in args.input_dir.iterdir() if path.is_dir())
    if not family_dirs:
        raise ValueError("No family directories found")

    out = args.out / "chromevol_input_inspection"
    out.mkdir(parents=True, exist_ok=True)
    summaries, species, codes = [], [], Counter()
    lines = ["ChromEvol FASTA/tree input inspection", "=" * 64]
    for directory in family_dirs:
        summary, rows, family_codes = inspect_family(directory)
        summaries.append(summary)
        species.extend(rows)
        codes.update(family_codes)
        message = (f"{directory.name}: counts={summary['n_counts']}, "
                   f"lifeform={summary['n_lifeform']}, tree={summary['n_tree']}, "
                   f"counts missing lifeform={summary['n_counts_without_lifeform']}")
        print(message)
        lines.append(message)

    family_df = pd.DataFrame(summaries)
    species_df = pd.DataFrame(species)
    code_df = pd.DataFrame([{"code": code, "n_records": count}
                            for code, count in sorted(codes.items())], columns=["code", "n_records"])
    family_path = out / "family_input_summary.csv"
    species_path = out / "species_input_inventory.csv"
    code_path = out / "lifeform_code_frequencies.csv"
    summary_path = out / "input_inspection_summary.txt"
    family_df.to_csv(family_path, index=False)
    species_df.to_csv(species_path, index=False)
    code_df.to_csv(code_path, index=False)

    lines.extend(["", "=== OVERALL SUMMARY ===",
                  f"Families: {len(family_df)}",
                  f"Unique family-species pairs across input files: {len(species_df)}",
                  f"Unique family-species pairs in counts.fasta: {int(species_df['in_counts'].sum())}",
                  "", "=== LIFEFORM CODES (NOT YET INTERPRETED) ===",
                  code_df.to_string(index=False), "",
                  "=== FIRST 10 SPECIES ===", species_df.head(10).to_string(index=False)])
    save_text(summary_path, lines)
    print("\n" + "\n".join(lines[-10:]))
    log_success("inspect-input", args, [family_path, species_path, code_path, summary_path],
                "Audited ChromEvol FASTA/tree species sets and uninterpreted lifeform codes")
    print(f"\nChromEvol input inspection saved to: {out}")


# ============================================================
# Mode 3: Assemble species traits and family-level summaries
# ============================================================

TRAIT_COLUMNS = {"life_cycle": "LifeCycle", "woodiness": "Woodiness"}
LIFECYCLE_VALUES = {"annual": "Annual", "perennial": "Perennial"}
WOODINESS_VALUES = {"woody": "Woody", "non-woody": "Non-Woody"}
JOINT_VALUES = ["Annual_Non-Woody", "Annual_Woody", "Perennial_Non-Woody", "Perennial_Woody"]


def locate_trait_csv(base_dir, supplied=None):
    """Find the exact Poppenwimer trait CSV; never silently pick among multiple files."""
    if supplied is not None:
        if not supplied.is_file():
            raise FileNotFoundError(supplied)
        return supplied
    matches = sorted(base_dir.glob("*_LifeForm_Trait_Database.csv"))
    matches += sorted(base_dir.glob("LifeForm_Trait_Database.csv"))
    matches = list(dict.fromkeys(matches))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one LifeForm_Trait_Database.csv under {base_dir}; "
                         f"found {len(matches)}. Pass --trait-data explicitly.")
    return matches[0]


def load_trait_database(path):
    """Load the published categorical values and enforce one record per family/species."""
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype="string")
    frame.columns = frame.columns.str.lstrip("\ufeff").str.strip()
    required = {"Family", "Accepted Name", "LifeCycle", "Woodiness"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    frame["family"] = frame["Family"].map(normalize_name)
    frame["species"] = frame["Accepted Name"].map(normalize_name)
    if frame[["family", "species"]].isna().any().any() or (frame["species"] == "").any():
        raise ValueError("Trait database contains blank family/species keys")
    for field, values in (("LifeCycle", LIFECYCLE_VALUES), ("Woodiness", WOODINESS_VALUES)):
        raw = frame[field].str.strip()
        unknown = sorted(set(raw.dropna().str.casefold()) - set(values))
        if unknown:
            raise ValueError(f"Unrecognized {field} categories: {unknown}")
        frame[field] = raw.str.casefold().map(values)
    keys = ["family", "species"]
    duplicates = frame.duplicated(keys, keep=False)
    if duplicates.any():
        frame.loc[duplicates, keys + ["LifeCycle", "Woodiness"]].to_csv(
            path.parent / "poppenwimer_duplicate_keys_review.csv", index=False)
        raise ValueError(f"{duplicates.sum()} duplicate family/species rows in trait database")
    return frame[keys + ["LifeCycle", "Woodiness"]]


def fasta_species(path):
    """Return the normalized species in counts.fasta, with strict duplicate checking."""
    if not path.is_file():
        raise FileNotFoundError(path)
    names = [species for species, _ in read_fasta(path)]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate species in {path}")
    if not names:
        raise ValueError(f"No species found in {path}")
    return names


def write_trait_fasta(path, species_and_values):
    """Two-line FASTA-style trait file; NA means unavailable classification."""
    lines = []
    for name, value in species_and_values:
        lines.extend([f">{name}", str(value) if pd.notna(value) else "NA"])
    save_text(path, lines)


def percentage(numerator, denominator):
    return round(100 * numerator / denominator, 4) if denominator else float("nan")


def run_assemble(args):
    """Produce life-cycle, woodiness and joint trait FASTA files and summaries."""
    if not args.input_dir.is_dir():
        raise FileNotFoundError(args.input_dir)
    trait_path = locate_trait_csv(args.out, args.trait_data)
    traits = load_trait_database(trait_path)

    if args.families_file:
        families = read_families(args.families_file)
    else:
        families = sorted(p.name for p in args.input_dir.iterdir()
                          if p.is_dir() and not p.name.startswith(".")
                          and (p / "counts.fasta").is_file())
    exclusions = {normalize_name(f) for f in args.exclude_families}
    families = [family for family in families if family not in exclusions]
    if not families:
        raise ValueError("No families selected")

    base = args.out / "assembled_traits"
    per_family = base / "per_family"
    base.mkdir(parents=True, exist_ok=True)
    outputs, species_frames = [], []
    family_names = set(traits["family"])
    for family in families:
        source = args.input_dir / family / "counts.fasta"
        names = fasta_species(source)
        species_frames.append(pd.DataFrame({"family": family, "species": names}))
        if family not in family_names:
            print(f"NOTE: {family} has no Poppenwimer family records")

    species = pd.concat(species_frames, ignore_index=True)
    merged = species.merge(traits, on=["family", "species"], how="left",
                           validate="one_to_one", indicator=True)
    merged["matched_name"] = merged["_merge"].eq("both")
    merged = merged.drop(columns="_merge")
    merged["joint"] = pd.Series(pd.NA, index=merged.index, dtype="string")
    both = merged["LifeCycle"].notna() & merged["Woodiness"].notna()
    merged.loc[both, "joint"] = (merged.loc[both, "LifeCycle"] + "_" +
                                   merged.loc[both, "Woodiness"])

    trait_specs = {
        "life_cycle": ("LifeCycle", ["Annual", "Perennial"]),
        "woodiness": ("Woodiness", ["Woody", "Non-Woody"]),
        "joint": ("joint", JOINT_VALUES),
    }
    summaries = {name: [] for name in trait_specs}
    for family, group in merged.groupby("family", sort=True):
        for trait, (column, categories) in trait_specs.items():
            folder = per_family / family
            folder.mkdir(parents=True, exist_ok=True)
            fasta_path = folder / f"{trait}.fasta"
            write_trait_fasta(fasta_path, zip(group["species"], group[column]))
            outputs.append(fasta_path)
            n_total = len(group)
            n_known = int(group[column].notna().sum())
            row = {"family": family, "n_species": n_total,
                   "n_matched": int(group["matched_name"].sum()),
                   "pct_matched": percentage(int(group["matched_name"].sum()), n_total),
                   "n_known": n_known, "n_missing": n_total - n_known,
                   "pct_known": percentage(n_known, n_total),
                   "pct_missing": percentage(n_total - n_known, n_total)}
            for category in categories:
                key = category.lower().replace("-", "_")
                n = int(group[column].eq(category).fillna(False).sum())
                row[f"n_{key}"] = n
                row[f"pct_{key}"] = percentage(n, n_total)
                row[f"pct_{key}_among_known"] = percentage(n, n_known)
            summaries[trait].append(row)

    match_path = base / "species_trait_matches.csv"
    merged.to_csv(match_path, index=False)
    outputs.append(match_path)
    master = pd.DataFrame({"family": sorted(families)})
    for trait, rows in summaries.items():
        summary = pd.DataFrame(rows).sort_values("family")
        path = base / f"{trait}_family_summary.csv"
        summary.to_csv(path, index=False)
        outputs.append(path)
        # Primary features use the denominator with observed classification.
        featured = [c for c in summary.columns if c.startswith("pct_") and c.endswith("_among_known")]
        compact = summary[["family", "pct_known", "pct_missing"] + featured].copy()
        compact.columns = ["family"] + [f"{trait}_{c}" for c in compact.columns[1:]]
        master = master.merge(compact, on="family", how="left", validate="one_to_one")

    master_path = base / "family_traits_master.csv"
    master.to_csv(master_path, index=False)
    outputs.append(master_path)
    text = ["Poppenwimer trait assembly", f"Trait source: {trait_path}",
            f"Reference species source: counts.fasta", f"Families: {len(families)}",
            f"Family-species records: {len(merged)}",
            f"Exact matches: {int(merged['matched_name'].sum())} "
            f"({percentage(int(merged['matched_name'].sum()), len(merged)):.2f}%)"]
    for trait, (column, _) in trait_specs.items():
        known = int(merged[column].notna().sum())
        text.append(f"{trait}: {known}/{len(merged)} classified ({percentage(known, len(merged)):.2f}%)")
    text.extend(["", "Percentages in summary CSVs:",
                 "pct_<category> = percent of ALL ChromEvol species;",
                 "pct_<category>_among_known = percent of species classified for that trait.",
                 "Missing is always calculated using ALL ChromEvol species.",
                 "NA in FASTA means unknown or unmatched; no inference is performed.",
                 "All values in percentage units (0 to 100), not fractions."])
    report_path = base / "assembly_summary.txt"
    save_text(report_path, text)
    outputs.append(report_path)
    print("\n".join(text))
    print(f"\nSaved outputs under: {base}")
    log_success("assemble", args, outputs, "Created species-level life-form FASTAs and family trait summaries")



# ============================================================
# Mode 4: Create analysis-specific subsets of assembled traits
# ============================================================

DEFAULT_FAMILY_LISTS = {
    "all_95": Path("input_data/families_for_analysis.txt"),
    "dupl": Path("input_data/filtered_families/range25_events15_size50/dupl_families.txt"),
    "gain": Path("input_data/filtered_families/range25_events15_size50/gain_families.txt"),
    "loss": Path("input_data/filtered_families/range25_events15_size50/loss_families.txt"),
}

SUBSET_CSVS = [
    "life_cycle_family_summary.csv",
    "woodiness_family_summary.csv",
    "joint_family_summary.csv",
    "family_traits_master.csv",
    "species_trait_matches.csv",
]


def run_subsets(args):
    """Reuse assembled CSVs to produce focused views; never rerun trait matching."""
    source_dir = args.out / "assembled_traits"
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Assembly directory not found: {source_dir}. Run 'assemble' first.")

    lists = {
        "all_95": args.families_file,
        "dupl": args.dupl_families,
        "gain": args.gain_families,
        "loss": args.loss_families,
    }
    selected = {name: read_families(path) for name, path in lists.items()}
    frames = {}
    for filename in SUBSET_CSVS:
        file = source_dir / filename
        if not file.is_file():
            raise FileNotFoundError(f"Missing assembled CSV: {file}")
        df = pd.read_csv(file, encoding="utf-8-sig")
        if "family" not in df.columns:
            raise ValueError(f"Missing family column in {file}")
        df["family"] = df["family"].map(normalize_name)
        if filename != "species_trait_matches.csv" and df["family"].duplicated().any():
            raise ValueError(f"Duplicate family keys in {file}")
        frames[filename] = df

    master_families = set(frames["family_traits_master.csv"]["family"])
    species_families = set(frames["species_trait_matches.csv"]["family"])
    # Check everything before writing any subset (avoid partial results).
    for name, families in selected.items():
        missing = set(families) - master_families
        missing_species = set(families) - species_families
        if missing or missing_species:
            raise ValueError(
                f"Subset '{name}' requests families absent from existing assembly. "
                f"Missing from master: {sorted(missing)}; "
                f"missing from species: {sorted(missing_species)}. "
                "Rerun 'assemble' with all target families included (no exclusions), "
                "then rerun 'subsets'."
            )
        for filename, df in frames.items():
            absent = set(families) - set(df["family"])
            if absent:
                raise ValueError(f"{filename} lacks families required by {name}: {sorted(absent)}")

    output_files = []
    for name, families in selected.items():
        destination = source_dir / "subsets" / name
        destination.mkdir(parents=True, exist_ok=True)
        requested = set(families)
        for filename, df in frames.items():
            subset = df.loc[df["family"].isin(requested)].copy()
            sort_columns = ["family"] + (["species"] if "species" in subset.columns else [])
            subset = subset.sort_values(sort_columns)
            out_file = destination / filename
            subset.to_csv(out_file, index=False)
            output_files.append(out_file)

        species = frames["species_trait_matches.csv"]
        species = species.loc[species["family"].isin(requested)]
        n_total = len(species)
        n_matched = int(species["matched_name"].astype(str).str.casefold().eq("true").sum())
        summary = [
            f"Subset: {name}",
            f"Family list: {lists[name]}",
            f"Families requested: {len(families)}",
            f"Families in outputs: {species['family'].nunique()}",
            f"Species records: {n_total}",
            f"Exact species matches: {n_matched} ({percentage(n_matched, n_total):.2f}%)",
        ]
        for trait, column in (("life_cycle", "LifeCycle"), ("woodiness", "Woodiness"), ("joint", "joint")):
            n_known = int(species[column].notna().sum())
            summary.append(f"{trait}: {n_known}/{n_total} classified ({percentage(n_known, n_total):.2f}%)")
        summary.extend([
            "",
            "Each CSV is an exact family-filtered view of the original assembled data.",
            "pct_<category>_among_known uses only species classified for that trait.",
            "pct_missing uses all ChromEvol species in each family.",
            "No per-family FASTA files are duplicated in subsets.",
            "Filtering is for convenience; no quality or informativeness exclusion is applied here.",
        ])
        summary_path = destination / "assembly_summary.txt"
        save_text(summary_path, summary)
        output_files.append(summary_path)
        print("\n".join(summary) + f"\nSaved: {destination}\n")

    log_success("subsets", args, output_files, "Exported four family-list subsets from existing Poppenwimer trait assembly")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="run", required=True)

    general = subparsers.add_parser("general", help="Download and inspect Poppenwimer data")
    general.add_argument("--out", type=Path, default=DEFAULT_OUT)
    general.add_argument("--max-mb", type=float, default=200)
    general.add_argument("--max-zip-member-mb", type=float, default=100)

    inspect_input = subparsers.add_parser("inspect-input", help="Audit species across ChromEvol input files")
    inspect_input.add_argument("--input-dir", type=Path, default=DATABASE_INPUT_DIR)
    inspect_input.add_argument("--families-file", type=Path)
    inspect_input.add_argument("--out", type=Path, default=DEFAULT_OUT)

    assemble = subparsers.add_parser("assemble", aliases=["compare"],
                                     help="Match counts.fasta to Poppenwimer; export trait FASTAs and summaries")
    assemble.add_argument("--input-dir", type=Path, default=DATABASE_INPUT_DIR)
    assemble.add_argument("--families-file", type=Path, help="Optional one-family-per-line file")
    assemble.add_argument("--trait-data", type=Path, help="LifeForm_Trait_Database.csv (auto-discovered if omitted)")
    assemble.add_argument("--out", type=Path, default=DEFAULT_OUT)
    assemble.add_argument("--exclude-families", nargs="*", default=[],
                          help="Optional families to exclude (default: none; keep Meliaceae)")
    subsets = subparsers.add_parser("subsets", help="Create analysis-family subsets using existing assembled CSVs")
    subsets.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Poppenwimer output directory")
    subsets.add_argument("--families-file", type=Path, default=DEFAULT_FAMILY_LISTS["all_95"])
    subsets.add_argument("--dupl-families", type=Path, default=DEFAULT_FAMILY_LISTS["dupl"])
    subsets.add_argument("--gain-families", type=Path, default=DEFAULT_FAMILY_LISTS["gain"])
    subsets.add_argument("--loss-families", type=Path, default=DEFAULT_FAMILY_LISTS["loss"])

    return parser.parse_args()


def main():
    args = parse_args()
    if args.run == "general":
        run_general(args)
    elif args.run == "inspect-input":
        run_inspect_input(args)
    elif args.run in ("assemble", "compare"):
        run_assemble(args)
    elif args.run == "subsets":
        run_subsets(args)


if __name__ == "__main__":
    main()
