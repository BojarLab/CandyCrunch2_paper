"""
Convert a prepared dataset of CandyCrunch's 2024 pipeline (CandyCrunch 0.6.0, e.g. splits/prepared_datasets_full20240110/) into the
format candycrunch_training/training_script.py reads, in place, so that it trains as --dataset full20240110:

    python convert_2024_dataset.py                    # splits/prepared_datasets_full20240110/, split GShS
    python convert_2024_dataset.py --check            # read and report only, write nothing
    python convert_2024_dataset.py --dataset <name> --split <split>

The 2024 spectra already have today's nine fields, in today's order and with today's codes (process_for_inference of CandyCrunch
0.6.0 and 1.0.2 code mode, LC, derivatization, ion trap and glycan class alike, and bin and normalize retention time alike):
binned_intensities, mz_remainder, compositional_vector, glycan_type, RT2, mode, lc, modification, trap. What changes:

- glycans.pkl: the 2024 list of glycan strings becomes the table the training script reads, with the columns glycan and
  glycan_comp, as build_training_pickles.py writes it.
- The spectra go from float64 to float32, as build_training_pickles.py stores them (half the memory, in the training process and in
  each DataLoader worker), scaled to sum 1 where they do not (transform_mz's augmentation thresholds are fractions of that sum).
- The last bin is emptied: 0.6.0's binning put the peaks outside m/z 39.714-3000 there (and only those: the in-range peaks fill
  the other 2047 bins), with remainders of about -2960 below the range; CandyCrunch 1.0.2 leaves them out, so its last bin is empty.
- Spectra whose label glycowork can no longer read are left out (training_script.py stops on such a glycan).
- The third field, the 2024 compositional vector, is kept, but training_script.py replaces it with the composition of the label's
  class in today's vocabulary as it loads the spectra.

What a 2024 dataset does not have, and this cannot add: member spectra (so --resample-dataset avg has nothing to re-pool and explode
nothing to split: both train on the stored spectra, identically), candidate masks (needed only with --candidate-sets) and the list
of validation runs (runs_test_<split>.json, with which pretraining leaves those runs out of its spectra).

The original files move to original/ in the dataset folder, and a second run reads them from there.
"""

import argparse
import collections
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from glycowork.motif.graph import glycan_to_nxGraph
from glycowork.motif.processing import canonicalize_composition
from glycowork.motif.tokenization import glycan_to_composition

REPO_DIR = Path(__file__).resolve().parent
FIELDS = ["binned_intensities", "mz_remainder", "compositional_vector", "glycan_type", "RT2", "mode", "lc", "modification", "trap"]
NUM_BINS = 2048
BIN_WIDTH = (3000 - 39.714) / (NUM_BINS - 1)  # CandyCrunch's bin edges: np.linspace(39.714, 3000, 2048)
# The codes process_for_inference gives (CandyCrunch 0.6.0 and 1.0.2 alike), and the embedding sizes of the CandyCrunch models
CODES = {"glycan_type": {0: "O", 1: "N", 2: "free/lipid"}, "mode": {0: "positive", 1: "negative"},
         "lc": {0: "PGC", 1: "C18", 2: "other"}, "modification": {0: "reduced", 1: "permethylated", 2: "other"},
         "trap": {0: "linear", 1: "orbitrap", 2: "amazon", 3: "other"}}
EMBEDDING_SIZES = {"glycan_type": 5, "mode": 3, "lc": 4, "modification": 4, "trap": 5}


def composition_string(glycan):
    """build_training_pickles.py's glycan_comp (as H5N4F1), or None where glycowork cannot read the glycan or build its graph."""
    try:
        composition = glycan_to_composition(glycan)
        if not composition:
            return None
        glycan_to_nxGraph(glycan)
        return canonicalize_composition("".join(f"{name}{count}" for name, count in composition.items()), as_string=True)
    except Exception:
        return None


def load(path):
    with open(path, "rb") as file:
        return pickle.load(file)


def convert_spectra(inputs, keep, name, write):
    """The kept spectra as nine-field float32 tuples, and a report. The 2024 list is emptied as it is read, so that its float64 arrays
    are freed as the float32 ones are made (the peak memory stays near the size of the 2024 file)."""
    if isinstance(inputs, pd.DataFrame):
        missing = [field for field in FIELDS if field not in inputs.columns]
        if missing:
            raise SystemExit(f"{name} is a table without the columns {missing}; its columns are {list(inputs.columns)}")
        inputs = list(inputs[FIELDS].itertuples(index=False, name=None))
    if len(inputs) != len(keep):
        raise SystemExit(f"{name} has {len(inputs)} spectra but its labels {len(keep)}")
    converted, sums, rts, remainder_max, wrapped, empty = [], [], [], 0.0, 0, 0
    codes = {field: collections.Counter() for field in CODES}
    for index in range(len(inputs)):
        sample = inputs[index]
        inputs[index] = None
        if len(sample) < len(FIELDS):
            raise SystemExit(f"{name}[{index}] has {len(sample)} fields, not the nine of 2024: {FIELDS}")
        intensities = np.asarray(sample[0], dtype=np.float32)
        remainders = np.asarray(sample[1], dtype=np.float32)
        if intensities.shape != (NUM_BINS,) or remainders.shape != (NUM_BINS,):
            raise SystemExit(f"{name}[{index}]: the spectrum and remainders have the shapes {intensities.shape} and {remainders.shape}, "
                             f"not ({NUM_BINS},)")
        values = dict(zip(FIELDS[3:], sample[3:9]))
        for field in CODES:
            codes[field][int(values[field])] += 1
        rts.append(float(values["RT2"]))
        if not keep[index]:
            continue
        # Peaks outside the binned range, which 0.6.0 put into the last bin
        if intensities[-1] != 0 or remainders[-1] != 0:
            intensities[-1] = remainders[-1] = 0
            wrapped += 1
        total = float(intensities.sum())
        sums.append(total)
        if total > 0:
            intensities /= total
        else:
            empty += 1
        remainder_max = max(remainder_max, float(remainders.max()))
        if write:
            converted.append((intensities, remainders, np.asarray(sample[2], dtype=np.float32), int(values["glycan_type"]),
                              float(values["RT2"]), int(values["mode"]), int(values["lc"]), int(values["modification"]), int(values["trap"])))
    report = [f"{name}: {len(keep):,} spectra, {int(np.sum(keep)):,} kept"]
    sums = np.asarray(sums)
    report.append(f"  sum of each spectrum: median {np.median(sums):.4g} (from {sums.min():.4g} to {sums.max():.4g}); "
                  + ("already 1" if np.allclose(sums[sums > 0], 1, rtol=1e-3) else "scaled to 1"))
    report.append(f"  peaks outside m/z 39.714-3000 emptied from the last bin: {wrapped:,} spectra; all-zero spectra: {empty:,}")
    report.append(f"  largest m/z remainder {remainder_max:.3f} (a bin is {BIN_WIDTH:.3f} wide)")
    rts = np.asarray(rts)
    report.append(f"  RT2: from {rts.min():.3f} to {rts.max():.3f}, median {np.median(rts):.3f} (retention time / max(run's last, 30 min))")
    problems = []
    for field, counts in codes.items():
        names = ", ".join(f"{CODES[field].get(code, f'code {code}')} {count:,}" for code, count in sorted(counts.items()))
        report.append(f"  {field}: {names}")
        unknown = sorted(code for code in counts if code not in CODES[field])
        if any(code < 0 or code >= EMBEDDING_SIZES[field] for code in counts):
            problems.append(f"{field} has codes {sorted(counts)}, outside the model's {EMBEDDING_SIZES[field]} embeddings")
        elif unknown:
            report.append(f"  WARNING: {field} codes {unknown} are not codes CandyCrunch gives at inference")
    if np.percentile(rts, 99) > 1.5:
        problems.append("RT2 looks like minutes, not retention time scaled to the run")
    if problems:
        raise SystemExit("\n".join(report + ["Not converted: " + "; ".join(problems)]))
    return converted, report


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="full20240110", help="prepared dataset name: splits/prepared_datasets_<name>/")
    parser.add_argument("--split", default="GShS")
    parser.add_argument("--check", action="store_true", help="read and report only, write nothing")
    args = parser.parse_args()

    dataset_dir = REPO_DIR / "splits" / f"prepared_datasets_{args.dataset}"
    names = ["glycans.pkl"] + [f"{kind}_{part}_{args.split}.pkl" for kind in ("X", "y") for part in ("train", "test")]
    original_dir = dataset_dir / "original"
    source_dir = original_dir if all((original_dir / name).is_file() for name in names) else dataset_dir
    missing = [name for name in names if not (source_dir / name).is_file()]
    if missing:
        raise SystemExit(f"{source_dir} lacks {missing}")
    print(f"Reading {source_dir}")

    glycans = load(source_dir / "glycans.pkl")
    if isinstance(glycans, pd.DataFrame):
        raise SystemExit("glycans.pkl is already a table (today's format); nothing to convert")
    compositions = {glycan: composition_string(glycan) for glycan in sorted(set(glycans))}
    unreadable = sorted(glycan for glycan, composition in compositions.items() if composition is None)
    table = pd.DataFrame({"glycan": [glycan for glycan in compositions if glycan not in unreadable]})
    table["glycan_comp"] = table["glycan"].map(compositions)
    print(f"glycans.pkl: {len(compositions):,} glycans ({len(glycans) - len(compositions)} duplicate entries), {len(unreadable)} that "
          f"glycowork cannot read: {unreadable if len(unreadable) <= 5 else unreadable[:5] + ['...']}")

    # A spectrum stays if its label is in the table: readable, and listed in glycans.pkl
    known = set(table["glycan"])
    labels = {part: load(source_dir / f"y_{part}_{args.split}.pkl") for part in ("train", "test")}
    keeps = {part: np.fromiter((label in known for label in labels[part]), dtype=bool, count=len(labels[part])) for part in labels}
    outputs = {}
    try:
        for part in ("test", "train"):  # the smaller first; each is written and freed before the next is read
            name = f"X_{part}_{args.split}.pkl"
            spectra, report = convert_spectra(load(source_dir / name), keeps[part], name, write=not args.check)
            print("\n".join(report))
            if args.check:
                continue
            outputs[name] = dataset_dir / f"{name}.converting"
            with open(outputs[name], "wb") as file:
                pickle.dump(spectra, file, protocol=pickle.HIGHEST_PROTOCOL)
            del spectra
            y_name = f"y_{part}_{args.split}.pkl"
            outputs[y_name] = dataset_dir / f"{y_name}.converting"
            with open(outputs[y_name], "wb") as file:
                pickle.dump([label for label, keep in zip(labels[part], keeps[part]) if keep], file, protocol=pickle.HIGHEST_PROTOCOL)
    except BaseException:
        for path in outputs.values():  # the originals are untouched; the half-done conversion goes
            path.unlink(missing_ok=True)
        raise
    if args.check:
        print("Checked only (--check): nothing written")
        return
    outputs["glycans.pkl"] = dataset_dir / "glycans.pkl.converting"
    with open(outputs["glycans.pkl"], "wb") as file:
        pickle.dump(table, file, protocol=pickle.HIGHEST_PROTOCOL)

    # Only now, with everything written, do the originals move aside and the converted files take their names
    if source_dir == dataset_dir:
        original_dir.mkdir(exist_ok=True)
        for name in names:
            (dataset_dir / name).rename(original_dir / name)
        print(f"The original files are in {original_dir}")
    for name, path in outputs.items():
        path.replace(dataset_dir / name)
    print(f"Converted {dataset_dir}: train with --dataset {args.dataset} --split {args.split}")


if __name__ == "__main__":
    main()
