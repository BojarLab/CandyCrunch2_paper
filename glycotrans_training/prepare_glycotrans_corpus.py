"""GlycoBERT and GlycoBART training files from a CandyCrunch prepared dataset: GenerateMSCorpus.ipynb and PrepareTensor(s).ipynb
run on splits/prepared_datasets_<dataset>/train_second_GShS.pkl, the labeled inputs of CandyCrunch's training split.

    python glycotrans_training/prepare_glycotrans_corpus.py       # splits/prepared_datasets_full20261109

writes glycotrans_training/corpus_glycobert/ and glycotrans_training/corpus_glycobart/ (--output-dir), each holding what its training
script reads; the training scripts read them from there unless the working directory holds a corpus (the paper's settings; one model
per seed, 42,123,456,789,999 unless an eighth argument such as 42,123 names others):

    python glycotrans_training/Training_GlycoBert.py              # saved in trained_models/glycobert_models
    python glycotrans_training/Training_GlycoBart.py              # saved in trained_models/glycobart_models

The last epoch of each seed is saved as <save_dir>/SD<seed>/output_e<n> (GlycoBERT) or epoch_<n> (GlycoBART), a folder that
tests/evaluate_GlycoTrans_models.py finds anywhere under trained_models/ and evaluates.

corpus_glycobert: full_corpus_mz.txt, vocab_glycobert.txt, label.pkl, glycan_classes.pkl (the glycan of each label), full_tensor.pt
corpus_glycobart: full_corpus_mz_bart.txt, full_corpus_glycan.txt, vocab_glycobart.txt, glycans.pkl (the glycans of its targets),
                  input_corpus.pt, output_corpus.pt
Both get resample_inputs.pkl, each input's pooled peaks and member spectra (member_inputs), from which the training scripts re-pool a
random subset of members each time the input is drawn, as CandyCrunch's training (resampled_dataset.py), and corpus_info.json, which the
training scripts save with each model.

The MS sentences are GenerateMSCorpus' (generate_corpus_mz, process_peak_d, its m/z and RT bins) of the inputs CandyCrunch's model
gets, so that CandyCrunch's evaluation (tests/glycotrans_adapter.py) writes the same sentences at inference:
  - LC_type, mode, modification, trap and glycan_type: the codes CandyCrunch's model gets (lc, mode, modification, trap and
    glycan_type in the table, as X_train holds them), written as the words below. lc, mode, modification and trap are coded as
    process_for_inference codes them. glycan_type is the label's glycowork class (as the data processing that built Final_Data
    codes it, get_glycan_label: O 0, N 1, free or lipid 2, any other 3), whereas process_for_inference codes the run's class (O 0, N 1,
    free or lipid 2), so 3 only occurs in training, for CandyCrunch's model as for these
  - ionization and fragmentation: one word each, as CandyCrunch's pipeline gives a model neither
  - the RT word from RT2, the RT CandyCrunch's model gets (divided by max(the run's last RT, 30), as GenerateMSCorpus divides it)
  - the peaks of peak_d, a dict in these tables: GenerateMSCorpus' process_peak_d only reads it from a str (ast.literal_eval) and
    would leave every sentence without peaks
1-build_training_pickles.py stores m/z and RT2 as float32; corpus_info.json records their types, so the adapter rounds its inputs
the same way before binning them.
GlycoBERT's classes are the training glycans in sorted order, as GenerateMSCorpus numbers them. GlycoBART's targets are the antennae
of glycans_antennae_generated.csv (create_antennae.py), without the glycans with curly brackets, as GenerateMSCorpus removes them.
"""

import argparse
import ast
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# (glycotrans_training/, this script's folder, is on sys.path when it runs): the authors' MSTokenizer.py, as in glycotrans 0.1.2,
# and resampled_dataset.py
# noinspection PyUnresolvedReferences
from MSTokenizer import GlycoBartTokenizer, GlycoBertTokenizer
# noinspection PyUnresolvedReferences
from resampled_dataset import build_inputs, select_inputs

HERE = Path(__file__).resolve().parent
REPO_DIR = HERE.parent
DATASET_DIR = REPO_DIR / "splits" / "prepared_datasets_full20261109"
SPLIT = "GShS"
# Bumped whenever the sentence changes; the evaluation adapter only reads models trained on its own sentence
SENTENCE = "candycrunch-1"

# CandyCrunch's codes (process_for_inference) as words
LC_WORDS = {0: "PGC", 1: "C18", 2: "other_lc"}
MODE_WORDS = {1: "negative", 0: "positive"}
MODIFICATION_WORDS = {0: "reduced", 1: "permethylated", 2: "other_modification"}
TRAP_WORDS = {0: "linear", 1: "orbitrap", 2: "amazon", 3: "other_trap"}
GLYCAN_TYPE_WORDS = {0: "O", 1: "N", 2: "free_lipid", 3: "other_type"}
IONIZATION = "other_ion"
FRAGMENTATION = "other_fragmentation"


# ============================================================
# GenerateMSCorpus.ipynb
# ============================================================

def bin_linear(min_val, max_val, size):
    bin_edges = np.arange(min_val, max_val+size, size)
    return bin_edges


def rt_binning(rt_value, RT_bin_edges):
    if isinstance(rt_value, (int, float)):
        binned_index = np.digitize([rt_value], RT_bin_edges)[0]
        return f'rt{binned_index}'
    else:
        return str(rt_value)


def mz_binning(mz_values, bin_edges):
    binned_indices = np.digitize(mz_values, bin_edges)
    return ['mz' + str(index) for index in binned_indices]


def peak_binning(peak_values, bin_edges):
    binned_indices = np.digitize(peak_values, bin_edges)
    return ['pk' + str(index) for index in binned_indices]


def process_peak_d(dict_string, mz_bin_edges, peak_bin_edges, threshold):
    try:
        # peak_d is a dict in CandyCrunch's tables, a str in glycoTrans' dataset.xlsx
        dict_data = ast.literal_eval(dict_string) if isinstance(dict_string, str) else dict_string
    except ValueError:
        return [], []

    # Normalize and threshold peak intensity
    total = sum(dict_data.values())
    if not total > 0:
        return [], []
    normalized_dict = {k: v / total for k, v in dict_data.items() if (v / total) > threshold}

    # Sort and bin the peaks
    sorted_dict = dict(sorted(normalized_dict.items(), key=lambda item: item[1], reverse=True))
    mzs = list(sorted_dict.keys())
    peaks = list(sorted_dict.values())
    binned_mzs = mz_binning(mzs, mz_bin_edges)
    binned_peaks = peak_binning(peaks, peak_bin_edges)

    return binned_mzs, binned_peaks


# The nine words before the peaks
PREFIX_COLUMNS = ['LC_type', 'mode', 'ionization', 'modification', 'trap', 'fragmentation', 'glycan_type', 'binned_RT', 'binned_mass']


def generate_corpus_mz(df):
    corpus = pd.DataFrame()
    corpus['sentence'] = df[['LC_type', 'mode', 'ionization', 'modification', 'trap', 'fragmentation', 'glycan_type', 'binned_RT', 'binned_mass']].agg(' '.join, axis=1)
    corpus['sentence'] += ' ' + df['binned_mz'].apply(' '.join)
    return corpus['sentence'].tolist()


def split_antenna(antenna):
    antenna = antenna.replace('(', ' ')
    antenna = antenna.replace(')', ' ')
    antenna = antenna.replace(',', ' ')
    return antenna.strip()


# Settings for binning (GenerateMSCorpus.ipynb; do not change)
threshold = 0.001
mz_bin_edges = bin_linear(39.714, 3000, 0.3)
peak_bin_edges = bin_linear(0, 1, 0.001)
RT_bin_edges = bin_linear(0, 1, 0.01)


def coded_words(codes, words, column, problems):
    """The word of each code; codes without one are added to problems (all columns are checked before stopping)"""
    codes = pd.Series(codes)
    known = codes.notna() & codes.isin(list(words))
    if not known.all():
        problems.append(f"{column} {codes[~known].value_counts(dropna = False).to_dict()} (rows per code)")
        return None
    return codes.astype(int).map(words).values


def process_data(table):
    """GenerateMSCorpus' process_data on CandyCrunch's model inputs: the columns generate_corpus_mz writes"""
    mz = "m/z" if "m/z" in table.columns else "reducing_mass"
    missing = {mz, "peak_d", "RT2", "glycan_type", "mode", "lc", "modification", "trap", "glycan"} - set(table.columns)
    if missing:
        raise KeyError(f"The table lacks the columns {sorted(missing)}")
    problems = []
    words = {name: coded_words(table[column], mapping, column, problems) for name, column, mapping in (
        ("LC_type", "lc", LC_WORDS), ("mode", "mode", MODE_WORDS), ("modification", "modification", MODIFICATION_WORDS),
        ("trap", "trap", TRAP_WORDS), ("glycan_type", "glycan_type", GLYCAN_TYPE_WORDS))}
    if problems:
        raise ValueError("Codes without a word: " + "; ".join(problems))
    df = pd.DataFrame({
        "LC_type": words["LC_type"],
        "mode": words["mode"],
        "ionization": IONIZATION,
        "modification": words["modification"],
        "trap": words["trap"],
        "fragmentation": FRAGMENTATION,
        "glycan_type": words["glycan_type"],
        "glycan": table["glycan"].astype(str).values,
    })
    # RT2 is already divided by the run's last RT (at least 30); rt_binning bins a Python float only
    df["binned_RT"] = [rt_binning(float(x), RT_bin_edges) for x in table["RT2"]]
    df["binned_mass"] = ['mz' + str(np.digitize(float(x), mz_bin_edges)) for x in table[mz]]
    processed = [process_peak_d(x, mz_bin_edges, peak_bin_edges, threshold) for x in table["peak_d"]]
    df["binned_mz"] = [p[0] for p in processed]
    df["binned_peak"] = [p[1] for p in processed]
    return df


def ms_words(df):
    """GenerateMSCorpus' MS vocabulary: the settings words of the data, every m/z and every RT word"""
    words = set()
    for column in ['LC_type', 'mode', 'ionization', 'modification', 'trap', 'fragmentation', 'glycan_type']:
        words.update(df[column].astype(str).dropna().unique())
    words = list(words)
    for index in range(0, len(mz_bin_edges) + 1):
        words.append('mz' + str(index))
    for index in range(0, len(RT_bin_edges) + 1):
        words.append('rt' + str(index))
    return words


def write_lines(path, lines):
    with open(path, 'w') as file:
        for line in lines:
            file.write(line + '\n')


def read_lines(path):
    with open(path, 'r') as file:
        return file.readlines()


# ============================================================
# Both models
# ============================================================

def write_resample_inputs(path, resample, info):
    """resample_inputs.pkl; info gets how many inputs have members to re-pool"""
    with open(path, 'wb') as file:
        pickle.dump(resample, file, protocol = pickle.HIGHEST_PROTOCOL)
    counts = resample["member_count"]
    info["resample_inputs"] = {"inputs": len(counts), "with_2_or_more_members": int((counts >= 2).sum()),
                               "mean_members": round(float(counts.mean()), 3) if len(counts) else 0.0}
    return info


def glycobert(df, out, max_seq_length, info, resample):
    """GenerateMSCorpus and PrepareTensors of glycobert/"""
    out.mkdir(parents = True, exist_ok = True)
    # Glycan class labels: the training glycans in sorted order
    classes = sorted(df['glycan'].unique())
    glycan_to_label = {g: i for i, g in enumerate(classes)}
    labels = df['glycan'].map(glycan_to_label).tolist()
    with open(out / 'label.pkl', 'wb') as file:
        pickle.dump(labels, file)
    with open(out / 'glycan_classes.pkl', 'wb') as file:
        pickle.dump(classes, file)
    write_lines(out / 'vocab_glycobert.txt', sorted(ms_words(df)))
    write_lines(out / 'full_corpus_mz.txt', generate_corpus_mz(df))
    # PrepareTensors.ipynb
    tokenizer = GlycoBertTokenizer([w.rstrip('\n') for w in read_lines(out / 'vocab_glycobert.txt')], max_seq_length = max_seq_length)
    torch.save(tokenizer.encode(read_lines(out / 'full_corpus_mz.txt')), out / 'full_tensor.pt')
    info = {**info, "model": "GlycoBERT", "inputs": len(df), "classes": len(classes), "vocab_size": tokenizer.vocab_size}
    info = write_resample_inputs(out / 'resample_inputs.pkl', resample, info)
    (out / 'corpus_info.json').write_text(json.dumps(info, indent = 1) + '\n')
    print(f"GlycoBERT: {len(df):,} inputs, {len(classes):,} classes, vocabulary {tokenizer.vocab_size:,} -> {out}", flush = True)


def glycobart(df, antennae_csv, out, max_seq_length, info, resample):
    """GenerateMSCorpus and PrepareTensor of glycobart/"""
    out.mkdir(parents = True, exist_ok = True)
    df_glycan_antenna = pd.read_csv(antennae_csv)
    glycan_to_antenna = dict(zip(df_glycan_antenna['glycan'], df_glycan_antenna['antenna']))
    # Glycans with curly brackets are marked for removal
    for glycan in glycan_to_antenna.keys():
        if '{' in glycan or '}' in glycan:
            glycan_to_antenna[glycan] = 'remove'
    df = df.assign(antenna = df['glycan'].map(glycan_to_antenna))
    curly = int((df['antenna'] == 'remove').sum())
    unmatched = int(df['antenna'].isna().sum())
    if unmatched:
        print(f"Warning: {unmatched:,} inputs have a glycan without antenna in {antennae_csv} and are left out", flush = True)
    df = df[df['antenna'].notna() & (df['antenna'] != 'remove')].copy()
    df['antenna'] = df['antenna'].apply(split_antenna)
    glycan_words = sorted({word for line in df['antenna'].unique() for word in line.split() if word})
    # A word in both lists would get one id for two places of the vocabulary list, and the tokenizer ids beyond its vocab_size
    shared = sorted(set(ms_words(df)).intersection(glycan_words))
    if shared:
        raise ValueError(f"Antenna words that are also MS words: {shared}")
    # The glycans the model learned to write, CandyCrunch's vocabulary for its structures at evaluation
    with open(out / 'glycans.pkl', 'wb') as file:
        pickle.dump(sorted(df['glycan'].unique()), file)
    write_lines(out / 'vocab_glycobart.txt', sorted(ms_words(df)) + glycan_words)
    write_lines(out / 'full_corpus_mz_bart.txt', generate_corpus_mz(df))
    write_lines(out / 'full_corpus_glycan.txt', df['antenna'])
    # PrepareTensor.ipynb
    tokenizer = GlycoBartTokenizer([w.rstrip('\n') for w in read_lines(out / 'vocab_glycobart.txt')], max_seq_length = max_seq_length)
    torch.save(tokenizer.encode(read_lines(out / 'full_corpus_mz_bart.txt')), out / 'input_corpus.pt')
    torch.save(tokenizer.encode(read_lines(out / 'full_corpus_glycan.txt')), out / 'output_corpus.pt')
    info = {**info, "model": "GlycoBART", "inputs": len(df), "left_out_curly": curly, "left_out_without_antenna": unmatched,
            "vocab_size": tokenizer.vocab_size}
    # The kept inputs' rows (df's index: positions in the table)
    info = write_resample_inputs(out / 'resample_inputs.pkl', select_inputs(resample, df.index.to_numpy()), info)
    (out / 'corpus_info.json').write_text(json.dumps(info, indent = 1) + '\n')
    print(f"GlycoBART: {len(df):,} inputs ({curly:,} with curly brackets left out), vocabulary {tokenizer.vocab_size:,} -> {out}", flush = True)


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type = Path, default = DATASET_DIR,
                        help = "a CandyCrunch prepared dataset (train_second_GShS.pkl); default: splits/prepared_datasets_full20261109")
    parser.add_argument("--antennae-csv", type = Path, default = None, help = "default: glycotrans_training/glycans_antennae_generated.csv")
    parser.add_argument("--output-dir", type = Path, default = None,
                        help = "default: glycotrans_training/; gets corpus_glycobert/ and corpus_glycobart/")
    parser.add_argument("--models", nargs = "+", choices = ["GlycoBERT", "GlycoBART"], default = ["GlycoBERT", "GlycoBART"])
    parser.add_argument("--max-seq-length", type = int, default = 512)
    args = parser.parse_args()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    antennae_csv = (args.antennae_csv or HERE / "glycans_antennae_generated.csv").expanduser().resolve()
    output_dir = (args.output_dir or HERE).expanduser().resolve()
    if "GlycoBART" in args.models and not antennae_csv.is_file():
        parser.error(f"No antenna file at {antennae_csv} (--antennae-csv)")

    source = dataset_dir / f"train_second_{SPLIT}.pkl"
    print(f"Reading {source} ...", flush = True)
    table = pd.read_pickle(source)
    df = process_data(table)
    # Each input's pooled peaks and member spectra, which the training scripts re-pool (resampled_dataset.py)
    if "member_inputs" not in table.columns:
        print("Warning: the table has no member_inputs; every input keeps its pooled spectrum", flush = True)
    member_lists = table["member_inputs"].tolist() if "member_inputs" in table.columns else [None] * len(table)
    resample = build_inputs(table["peak_d"].tolist(), member_lists, df[PREFIX_COLUMNS].agg(' '.join, axis = 1).tolist(),
                            df["binned_mz"].tolist())
    del member_lists
    # The types the precursor m/z and RT2 were binned from (float32 after 1-build_training_pickles' downcast_numeric)
    dtypes = {"m/z": str(table["m/z" if "m/z" in table.columns else "reducing_mass"].dtype), "RT2": str(table["RT2"].dtype)}
    del table
    empty = int((df['binned_mz'].map(len) == 0).sum())
    lengths = df['binned_mz'].map(len) + 11
    print(f"{len(df):,} training inputs; MS sentence words (with start and end word) median {int(lengths.median())}, "
          f"95th percentile {int(lengths.quantile(0.95))}; {(lengths > args.max_seq_length).mean():.2%} cut to {args.max_seq_length}; "
          f"{empty:,} without peaks", flush = True)
    tag = dataset_dir.name.removeprefix("prepared_datasets_")
    info = {"sentence": SENTENCE, "dataset": tag, "split": SPLIT, "source": str(source), "max_seq_length": args.max_seq_length,
            "dtypes": dtypes}
    if "GlycoBERT" in args.models:
        glycobert(df, output_dir / "corpus_glycobert", args.max_seq_length, info, resample)
    if "GlycoBART" in args.models:
        glycobart(df, antennae_csv, output_dir / "corpus_glycobart", args.max_seq_length, info, resample)


if __name__ == "__main__":
    main()
