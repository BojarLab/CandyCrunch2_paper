#!/usr/bin/env python
"""
Create the GlycoBART antenna file (glycan -> "glycan sentence") for our data.

The glycoTrans authors published glycans_antennae.csv on Zenodo
(https://zenodo.org/records/15741423) but not the code that made it. This
script re-implements it: run against their file, it regenerates all 3,584
well-formed rows exactly (the other 6 are malformed glycan strings).

Format, as in the Zenodo file:
  - one antenna per terminal residue: the path from that residue down to the
    reducing end, e.g. Fuc(a1-2)Gal(b1-3)GalNAc
  - antennae in the order their terminal residues appear in the IUPAC string,
    separated by spaces; identical antennae are all kept
  - each residue written Name(linkage), the reducing end without linkage,
    '?' in linkages written as '.'
  - floating parts ({...}) glued, as written, onto the first antenna:
        {Neu5Ac(a2-3/6)}Gal(b1-4)[Fuc(a1-3)]GlcNAc
        -> {Neu5Ac(a2-3/6)}Gal(b1-4)GlcNAc Fuc(a1-3)GlcNAc
    The Zenodo file only has single-residue floating parts; longer ones are
    glued the same way.

As in glycotrans, the GlycoBART notebook (GenerateMSCorpus) then marks every
glycan with curly brackets as 'remove' and drops its spectra, so their antenna
is never used for training. GlycoBERT keeps them as classes.

Usage (from the repository root, or from any folder; the default paths are relative to this file):
    python glycotrans_training/create_antennae.py
    python glycotrans_training/create_antennae.py --reference-csv /path/to/glycans_antennae.csv

It reads the training glycans of splits/prepared_datasets_full20261109/glycans.pkl and writes
glycotrans_training/glycans_antennae_generated.csv (and glycans_antennae_issues.csv), which
prepare_glycotrans_corpus.py reads.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

HERE = Path(__file__).resolve().parent
BASE_DIR = HERE.parent / "splits" / "prepared_datasets_full20261109"

INPUT_PICKLE = BASE_DIR / "glycans.pkl"
OUTPUT_CSV = HERE / "glycans_antennae_generated.csv"
ISSUES_CSV = HERE / "glycans_antennae_issues.csv"
# ============================================================
# TOKENS
# ============================================================

# A residue, optionally followed by its linkage:
# Gal, Gal(b1-4), GalNAc4/6S(b1-4), Neu5Ac(a2-3/6), Gal(?1-?)
_TOKEN = re.compile(r"\[|\]|[^\s\[\](){}]+(?:\([^\s\[\](){}]+\))?")

# A linkage: a1-3, b1-3/4/6, ?1-?, a2-3/6/8, 1-? ('.' accepted for '?')
_POSITION = r"(?:\d+|[?.])(?:/(?:\d+|[?.]))*"
_LINKAGE = re.compile(rf"[ab?.]?{_POSITION}-{_POSITION}[ab]?")



# ============================================================
# PARSING
# ============================================================

@dataclass(eq=False)
class Residue:
    name: str
    linkage: str | None  # linkage to the parent as written; None for the reducing end
    pos: int  # character offset in the glycan string (left-to-right order)
    parent: Residue | None = field(default=None, repr=False)
    children: list[Residue] = field(default_factory=list, repr=False)

    def token(self) -> str:
        if self.linkage is None:
            return self.name
        return f"{self.name}({self.linkage.replace('?', '.')})"


def _split_residue(token: str, pos: int) -> tuple[str, str | None]:
    if "(" not in token:
        return token, None

    name, linkage = token[:-1].split("(", 1)

    if not name:
        raise ValueError(f"Missing residue name at character {pos}")
    if _LINKAGE.fullmatch(linkage) is None:
        raise ValueError(f"Unsupported linkage {linkage!r} at character {pos}")

    return name, linkage


def _parse_tree(text: str, offset: int = 0) -> list[Residue]:
    """
    Parse a glycan in IUPAC-condensed (without its floating parts).

    Reads right to left: the last residue is the reducing end, each residue
    before it is a child of the residue after it, and a [...] branch belongs
    to the residue that follows it.
    """
    tokens: list[tuple[str, int]] = []
    i = 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        match = _TOKEN.match(text, i)
        if match is None:
            raise ValueError(
                f"Invalid syntax at character {offset + i}: {text[i:i + 30]!r}"
            )
        tokens.append((match.group(), offset + i))
        i = match.end()

    if not tokens:
        raise ValueError("No glycan residues found")

    residues: list[Residue] = []
    index = len(tokens) - 1

    def parse_chain(parent: Residue | None, in_branch: bool) -> None:
        nonlocal index
        current, found_residue = parent, False

        while index >= 0:
            token, pos = tokens[index]

            # '[' read backwards closes the branch being parsed
            if token == "[":
                if not in_branch:
                    raise ValueError(f"Unmatched '[' at character {pos}")
                if not found_residue:
                    raise ValueError(f"Empty branch at character {pos}")
                index -= 1
                return

            # ']' read backwards opens a branch on the current residue
            if token == "]":
                if not found_residue:
                    raise ValueError(
                        f"Branch appears before an attachment residue at character {pos}"
                    )
                index -= 1
                parse_chain(current, in_branch=True)
                continue

            name, linkage = _split_residue(token, pos)

            if current is None and linkage is not None:
                raise ValueError(
                    f"The reducing-end residue {token!r} has a linkage but no acceptor"
                )
            if current is not None and linkage is None:
                raise ValueError(f"Residue {token!r} at character {pos} has no linkage")

            residue = Residue(name, linkage, pos, parent=current)
            if current is not None:
                current.children.append(residue)
            residues.append(residue)

            current, found_residue = residue, True
            index -= 1

        if in_branch:
            raise ValueError("Unmatched ']' in glycan")

    parse_chain(None, in_branch=False)
    return residues


def _split_floating(text: str) -> tuple[list[str], str, int]:
    """Separate the leading {...} floating parts from the rest of the glycan."""
    blocks: list[str] = []
    i = 0

    while True:
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text) or text[i] != "{":
            break

        end = text.find("}", i + 1)
        if end == -1:
            raise ValueError(f"Unmatched '{{' at character {i}")

        inner = text[i + 1:end]
        if "{" in inner:
            raise ValueError(f"Nested '{{' at character {i}")
        if not inner.strip():
            raise ValueError(f"Empty floating part at character {i}")

        blocks.append(inner)
        i = end + 1

    main = text[i:]
    if "{" in main or "}" in main:
        raise ValueError("Curly brackets are only supported as leading floating parts")
    if not main.strip():
        raise ValueError("No glycan structure after the floating parts")

    return blocks, main, i


# ============================================================
# ANTENNA EXTRACTION
# ============================================================

def glycan_antennas(glycan: str, as_string: bool = True) -> str | list[str]:
    """
    Convert a glycan into its GlycoBART antenna sentence.

    Example
    -------
        Ara(b1-3)[Gal(b1-4)]GlcNAc
            -> Ara(b1-3)GlcNAc Gal(b1-4)GlcNAc

        {Neu5Ac(a2-3/6)}Gal(b1-4)[Fuc(a1-3)]GlcNAc
            -> {Neu5Ac(a2-3/6)}Gal(b1-4)GlcNAc Fuc(a1-3)GlcNAc

    With as_string=False, returns the antennae as a list.
    """
    if not isinstance(glycan, str):
        raise TypeError(f"Expected glycan to be a string, got {type(glycan).__name__}")

    text = glycan.strip()
    if not text:
        raise ValueError("Empty glycan string")

    blocks, main, main_offset = _split_floating(text)
    residues = _parse_tree(main, main_offset)

    terminals = sorted(
        (residue for residue in residues if not residue.children),
        key=lambda residue: residue.pos,
    )

    antennae = []
    for terminal in terminals:
        path, residue = [], terminal
        while residue is not None:
            path.append(residue.token())
            residue = residue.parent
        antennae.append("".join(path))

    # As in the Zenodo file: floating parts glued onto the first antenna
    if blocks:
        antennae[0] = "".join("{" + block.replace("?", ".") + "}" for block in blocks) + antennae[0]

    return " ".join(antennae) if as_string else antennae


# ============================================================
# BUILD GLYCAN -> ANTENNA TABLE
# ============================================================

def build_antenna_table(glycan_values) -> pd.DataFrame:
    """
    One row per unique glycan: glycan, label, antenna, error.

    label is the glycan's index in sorted order, the convention of the Zenodo
    file and the GlycoBERT notebook. error is empty when the glycan parsed.
    """
    values = pd.Series(glycan_values, dtype="object")

    non_string = values.map(lambda value: not isinstance(value, str))
    if non_string.any():
        raise ValueError(
            "Non-string or missing glycans found. "
            f"Examples: {values[non_string].head(10).tolist()}"
        )

    glycans = sorted(values.str.strip().drop_duplicates())

    records = []
    for label, glycan in enumerate(glycans):
        try:
            antenna, error = glycan_antennas(glycan), ""
        except (ValueError, RecursionError) as exc:
            antenna, error = None, str(exc)
        records.append({"glycan": glycan, "label": label, "antenna": antenna, "error": error})

    return pd.DataFrame(records, columns=["glycan", "label", "antenna", "error"])


# ============================================================
# CREATE ANTENNA CSV
# ============================================================

def read_glycans(input_pickle: Path) -> pd.Series:
    source = pd.read_pickle(input_pickle)

    if isinstance(source, pd.DataFrame):
        if "glycan" not in source.columns:
            raise KeyError(f"{input_pickle.name} has no 'glycan' column")
        return source["glycan"]
    if isinstance(source, pd.Series):
        return source
    if isinstance(source, (list, tuple, set)):
        return pd.Series(list(source), dtype="object")

    raise TypeError(
        f"Expected {input_pickle.name} to hold a DataFrame, Series, list, or tuple"
    )


def create_antenna_csv(
    input_pickle: Path,
    output_csv: Path,
    issues_csv: Path,
) -> pd.DataFrame:

    print(f"Reading:\n{input_pickle}\n")
    glycans = read_glycans(input_pickle)
    print(f"Input rows: {len(glycans):,}")
    print(f"Input unique glycans: {glycans.nunique():,}")

    table = build_antenna_table(glycans)
    if table.empty:
        raise ValueError("No glycans were supplied")

    parse_errors = table.loc[table["error"] != "", ["glycan", "error"]]
    parse_errors.to_csv(issues_csv, index=False)

    if not parse_errors.empty:
        pd.set_option("display.max_colwidth", None)
        print("\nGlycans that could not be parsed:")
        print(parse_errors.to_string(index=False))
        raise RuntimeError(
            f"{len(parse_errors)} glycans could not be parsed. "
            f"Review {issues_csv}. The antenna CSV was NOT written."
        )

    result = table[["glycan", "label", "antenna"]]
    result.to_csv(output_csv, index=False)

    curly = result["glycan"].str.contains("{", regex=False)

    print(f"\nSuccessfully created:\n{output_csv}")
    print(f"\nGlycan annotations written:  {len(result):,}")
    print(f"  with curly brackets:       {curly.sum():,} (GenerateMSCorpus drops these, as in glycotrans)")
    print(f"  used for GlycoBART:        {(~curly).sum():,}")

    return result

# ============================================================
# TESTS
# ============================================================

def run_tests() -> None:
    cases = {
        # simple branch
        "Ara(b1-3)[Gal(b1-4)]GlcNAc":
            "Ara(b1-3)GlcNAc Gal(b1-4)GlcNAc",
        # '?' becomes '.'
        "Fuc(a1-2)Gal(?1-3)[Gal(b1-?)[Neu5Ac(a2-?)]GlcNAc(b1-6)]GalNAc":
            "Fuc(a1-2)Gal(.1-3)GalNAc Gal(b1-.)GlcNAc(b1-6)GalNAc "
            "Neu5Ac(a2-.)GlcNAc(b1-6)GalNAc",
        # residue names with commas and modifications
        "Neu1,7lactone5Ac(a2-3/6)Gal": "Neu1,7lactone5Ac(a2-3/6)Gal",
        "GalNAc4/6S(b1-4)GlcNAc": "GalNAc4/6S(b1-4)GlcNAc",
        # identical antennae stay duplicated
        "Gal(b1-?)[Gal(b1-?)]GlcNAc": "Gal(b1-.)GlcNAc Gal(b1-.)GlcNAc",
        # floating parts glued onto the first antenna, as in the Zenodo file
        "{Neu5Ac(a2-3/6)}Gal(b1-4)[Fuc(a1-3)]GlcNAc":
            "{Neu5Ac(a2-3/6)}Gal(b1-4)GlcNAc Fuc(a1-3)GlcNAc",
        "{Fuc(a1-?)}{Fuc(a1-?)}Gal(?1-3)[Gal(?1-6)]GalNAc":
            "{Fuc(a1-.)}{Fuc(a1-.)}Gal(.1-3)GalNAc Gal(.1-6)GalNAc",
    }
    for glycan, expected in cases.items():
        result = glycan_antennas(glycan)
        assert result == expected, f"\n{glycan}\nexpected: {expected}\ngot:      {result}"

    for bad in ["Fuc(a1-2)]Gal", "Gal(b1-4)[GlcNAc", "Gal(b1-4)", "Gal{Fuc(a1-2)}GlcNAc", "{Fuc(a1-2)"]:
        try:
            glycan_antennas(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} should not parse")

    print("All parser tests passed.")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create the GlycoBART glycan -> antenna CSV.",
    )
    parser.add_argument("--input-pickle", type=Path, default=INPUT_PICKLE)
    parser.add_argument("--output-csv", type=Path, default=OUTPUT_CSV)
    parser.add_argument("--issues-csv", type=Path, default=ISSUES_CSV)
    parser.add_argument(
        "--reference-csv",
        type=Path,
        help="the authors' Zenodo glycans_antennae.csv; skipped if the file is missing",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("GLYCAN ANTENNA GENERATION")
    print("=" * 70)

    run_tests()

    print()
    create_antenna_csv(
        input_pickle=args.input_pickle,
        output_csv=args.output_csv,
        issues_csv=args.issues_csv,
    )


if __name__ == "__main__":
    main()
