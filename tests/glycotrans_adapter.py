"""GlycoBERT and GlycoBART (glycoTrans) models in CandyCrunch's evaluation, without changes to CandyCrunch's code.

glycoTrans (Abtheen et al., bioRxiv 2025.07.02.662857; https://github.com/CABSEL/glycotrans) is trained in the glycotrans
repository: training/prepare_candycrunch_corpus.py writes its corpus from a CandyCrunch prepared dataset, and
glycobert/TrainGlycoBertFull.py and glycobart/TrainGlycoBartFull.py save each epoch of each seed as a folder (the Hugging Face
model, its vocabulary, its glycan list and glycotrans_model.json). This module lets CandyCrunch's checkpoint selection
(candycrunch.checkpoint_context.use_checkpoint, and with it the checkpoint plugin of tests/test_CandyCrunch.py) take such a
folder, so the model is scored inside wrap_inference on the same test runs, candidate compositions and post-processing as
CandyCrunch's checkpoints. While it is active, it wraps two functions at runtime and restores them afterwards:

  - candycrunch.checkpoint.load_checkpoint: a model folder (or a file in it, such as the checkpoint-named .pt that
    evaluate_GlycoTrans_models.py writes there) gives a GlycoTransModel, a callable structure predictor, as wrap_inference
    takes any model that is not a torch module; any other checkpoint goes to the original function
  - candycrunch.prediction.process_for_inference: it keeps each model input's RT2 and glycan type and the run's coded settings,
    as CandyCrunch's model gets them, for the GlycoTransModel; a callable model's inputs do not hold them

Each input becomes the MS sentence prepare_candycrunch_corpus.py writes for a training input (the same words, bins and rounding):

    <LC> <mode> other_ion <modification> <trap> other_fragmentation <glycan type> rt<RT2 bin> mz<precursor m/z bin> mz<peak bin> ...

GlycoBERT returns its 25 most likely glycans and their probabilities, as glycoTrans' glycobert_inference does. GlycoBART writes
32 beams of at most 200 words (glycobart_inference), decoded to IUPAC as glycoTrans decodes them (convert_to_iupac, remove_glycans);
each gets the probability of its word sequence, and wrap_inference adds up beams that give the same structure.

Run from the repository root, with training/ on PYTHONPATH (training/evaluate_GlycoTrans_models.py does this for every model):

    PYTHONPATH=training python -m pytest -o addopts= -p candycrunch.checkpoint_plugin -p glycotrans_adapter \\
        --checkpoint training/glycotrans_models/<...>/SD42/output_e50 tests/test_CandyCrunch.py -k candycrunch_accuracy

or in Python:

    with glycotrans_hooks(), use_checkpoint("training/glycotrans_models/<...>/SD42/output_e50"):
        df_out = wrap_inference(spectra_filepath, "N")

GLYCOTRANS_BATCH_SIZE sets GlycoBERT's batch size (default 256) and GLYCOTRANS_GENERATION_BATCH_SIZE how many spectra share one
GlycoBART beam search (default 4; lower it if the GPU runs out of memory).
"""

from collections import OrderedDict
from contextlib import ExitStack, contextmanager
import functools
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import pickle

import numpy as np
import pytest

# prepare_candycrunch_corpus.py's SENTENCE: a model is only used with the sentences it was trained on
SENTENCE = "candycrunch-1"
MODEL_FILE = "glycotrans_model.json"
MODEL_CLASSES = ("GlycoBERT", "GlycoBART")
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json", "pytorch_model.bin.index.json")

# ============================================================
# MS sentences (prepare_candycrunch_corpus.py, from glycoTrans' GenerateMSCorpus.ipynb)
# ============================================================

# CandyCrunch's codes (process_for_inference) as words
LC_WORDS = {0: "PGC", 1: "C18", 2: "other_lc"}
MODE_WORDS = {1: "negative", 0: "positive"}
MODIFICATION_WORDS = {0: "reduced", 1: "permethylated", 2: "other_modification"}
TRAP_WORDS = {0: "linear", 1: "orbitrap", 2: "amazon", 3: "other_trap"}
# 3: a training label of no glycowork class (merge_train_pretrain.py); process_for_inference only gives 0-2
GLYCAN_TYPE_WORDS = {0: "O", 1: "N", 2: "free_lipid", 3: "other_type"}
IONIZATION = "other_ion"
FRAGMENTATION = "other_fragmentation"


def bin_linear(min_val, max_val, size):
    return np.arange(min_val, max_val + size, size)


THRESHOLD = 0.001
MZ_BIN_EDGES = bin_linear(39.714, 3000, 0.3)
RT_BIN_EDGES = bin_linear(0, 1, 0.01)


def peak_words(peak_d):
    """GenerateMSCorpus' process_peak_d: peaks above 0.1% of the total intensity, most intense first, as m/z bin words"""
    if isinstance(peak_d, str):
        import ast
        peak_d = ast.literal_eval(peak_d)
    total = sum(peak_d.values()) if peak_d else 0
    if not total > 0:
        return []
    normalized = {k: v / total for k, v in peak_d.items() if (v / total) > THRESHOLD}
    mzs = list(dict(sorted(normalized.items(), key = lambda item: item[1], reverse = True)).keys())
    return ['mz' + str(index) for index in np.digitize(mzs, MZ_BIN_EDGES)]


def ms_sentence(peak_d, mz, rt2, glycan_type, lc, mode, modification, trap):
    """The MS sentence of one input: precursor m/z and RT2 as Python floats of the type the training table stored them in"""
    words = [LC_WORDS[int(lc)], MODE_WORDS[int(mode)], IONIZATION, MODIFICATION_WORDS[int(modification)], TRAP_WORDS[int(trap)],
             FRAGMENTATION, GLYCAN_TYPE_WORDS[int(glycan_type)], f'rt{np.digitize([float(rt2)], RT_BIN_EDGES)[0]}',
             'mz' + str(np.digitize(float(mz), MZ_BIN_EDGES))]
    # generate_corpus_mz: the nine words, a space, then the peak words
    return ' '.join(words) + ' ' + ' '.join(peak_words(peak_d))


# ============================================================
# Tokenizers (glycoTrans' GlycoBertTokenizer and GlycoBartTokenizer)
# ============================================================

SPECIAL_TOKENS = {"GlycoBERT": ['[PAD]', '[CLS]', '[SEP]', '[UNK]', '[MASK]'],
                  "GlycoBART": ['<pad>', '<s>', '</s>', '<sep>', '<cls>', '<unk>', '<mask>']}


class Tokenizer:
    """glycoTrans' tokenizer of the training scripts (GlycoBertTokenizer/GlycoBartTokenizer of the vocabulary file): the special
    words first, start word + words (unknown ones as the unk word) + end word, cut to max_seq_length. batch pads to the
    longest sentence, not to max_seq_length: the attention mask hides padding, so the model outputs are the same"""

    def __init__(self, vocab_list, model_class, max_seq_length = 512):
        special = SPECIAL_TOKENS[model_class]
        combined = special + [word for word in vocab_list if word not in special]
        self.vocab = {word: idx for idx, word in enumerate(combined)}
        self.reverse_vocab = {idx: word for word, idx in self.vocab.items()}
        self.pad_id = self.vocab[special[0]]
        self.start_id, self.end_id, self.unk_id = (self.vocab[w] for w in (('[CLS]', '[SEP]', '[UNK]') if model_class == "GlycoBERT"
                                                                          else ('<s>', '</s>', '<unk>')))
        self.special_ids = {self.vocab[word] for word in special}
        self.max_seq_length = max_seq_length

    @property
    def vocab_size(self):
        return len(self.vocab)

    def ids(self, text):
        ids = [self.start_id] + [self.vocab.get(word, self.unk_id) for word in text.split()] + [self.end_id]
        return ids[:self.max_seq_length]

    def batch(self, texts):
        import torch
        rows = [self.ids(text) for text in texts]
        length = max(map(len, rows))
        ids = torch.full((len(rows), length), self.pad_id, dtype = torch.long)
        mask = torch.zeros((len(rows), length), dtype = torch.long)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row, dtype = torch.long)
            mask[i, :len(row)] = 1
        return ids, mask

    def decode(self, ids):
        """decode(skip_special_tokens = True)"""
        return ' '.join(self.reverse_vocab[i] for i in ids if i not in self.special_ids)


# ============================================================
# Generated antennae to IUPAC (glycoTrans' utils.py)
# ============================================================

def convert_to_antenna(text):
    words = text.split()

    def is_linkage(word):
        return (word[0] in ['a', 'b', '.'] or word[0].isdigit() or
                word[-1] in ['a', 'b', '.'] or word[-1].isdigit())

    reformatted_words = ["(" + word + ")" if is_linkage(word) else word for word in words]
    antenna = reformatted_words[0]
    for idx in range(1, len(reformatted_words)):
        current_word = reformatted_words[idx]
        prev_word = reformatted_words[idx - 1]
        # If previous word and current word are not linkages, then this is a start of new antenna
        if not prev_word.endswith(')') and not current_word.startswith('('):
            antenna += '. '
        antenna += current_word
    return antenna + '.'


def dict_to_iupac(d):
    if not isinstance(d, dict) or not d:
        return ""
    parts = [dict_to_iupac(value) + key for key, value in d.items()]
    if len(parts) > 1:
        return parts[0] + "[" + "][".join(parts[1:]) + "]"
    return "".join(parts)


def add_path_to_tree(tree, path):
    if not path:
        return
    if path[0] not in tree:
        tree[path[0]] = {}
    add_path_to_tree(tree[path[0]], path[1:])


def build_glycan_tree(paths):
    tree = {}
    for path in sorted(paths, key = len, reverse = True):
        add_path_to_tree(tree, list(reversed(path)))
    return tree


def antennae_to_paths(antennae):
    sentences = antennae.replace(')', ') ')[:-1]
    return [sentence.split() for sentence in sentences.split('. ') if sentence]


def convert_to_iupac(text):
    try:
        return dict_to_iupac(build_glycan_tree(antennae_to_paths(convert_to_antenna(text))))
    except IndexError:
        return None


def remove_glycans(glycans):
    """glycoTrans' remove_glycans on a list: malformed structures dropped, '.' written as '?'"""
    return [g.replace('.', '?') for g in glycans
            if not (g.startswith('[') or g.startswith('(') or g.endswith(']') or ')(' in g or '[(' in g)]


# ============================================================
# The model inside wrap_inference
# ============================================================

INPUTS_ATTR = "glycotrans_inputs"
# What process_for_inference gave the latest runs' inputs, by the key in their dataframe's attrs
_INPUTS = OrderedDict()
_KEYS = itertools.count(1)


class GlycoTransModel:
    """A GlycoBERT or GlycoBART model as wrap_inference's callable model: one list of (structure, probability) per input row.
    Not a torch module, which wrap_inference would run as a CandyCrunch model"""

    def __init__(self, model_class, model, tokenizer, glycans, device, info):
        self.model_class, self.model, self.tokenizer, self.device, self.info = model_class, model, tokenizer, device, info
        self.glycans = list(glycans)
        # build_training_pickles stores m/z and RT2 as float32; the corpus was binned from these
        dtypes = info.get("dtypes", {})
        self.mz_dtype, self.rt_dtype = np.dtype(dtypes.get("m/z", "float64")), np.dtype(dtypes.get("RT2", "float64"))
        self.batch_size = int(os.environ.get("GLYCOTRANS_BATCH_SIZE", 256))
        self.generation_batch_size = int(os.environ.get("GLYCOTRANS_GENERATION_BATCH_SIZE", 4))
        # glycoTrans' glycobart_inference
        self.generation = {"num_beams": 32, "num_return_sequences": 32, "max_length": 200, "early_stopping": True}
        self.top_k = 25
        self._cache = {}

    def __repr__(self):
        return f"GlycoTransModel({self.model_class}, seed {self.info.get('seed')}, epoch {self.info.get('epoch')})"

    def sentences(self, df_in):
        """The MS sentences of wrap_inference's inputs (one row per input, in input order; index m/z)"""
        if not len(df_in):
            return []
        record = _INPUTS.get(df_in.attrs.get(INPUTS_ATTR))
        if record is None:
            raise RuntimeError("GlycoTrans models need the RT2 and glycan type of each input from process_for_inference: "
                               "select the model with the glycotrans_adapter plugin or inside glycotrans_hooks()")
        if (len(df_in) != len(record["spec_id"]) or not np.array_equal(df_in["spec_id"].to_numpy(), record["spec_id"])
                or not np.array_equal(df_in.index.to_numpy(), record["mz"])):
            raise RuntimeError("The inputs do not match those process_for_inference gave for them")
        mzs = np.asarray(df_in.index.to_numpy(), dtype = np.float64).astype(self.mz_dtype)
        rts = np.asarray(record["RT2"], dtype = np.float64).astype(self.rt_dtype)
        codes = record["codes"]
        return [ms_sentence(peaks, mz, rt, glycan_type, codes["lc"], codes["mode"], codes["modification"], codes["trap"])
                for peaks, mz, rt, glycan_type in zip(df_in["peak_d"], mzs, rts, record["glycan_type"])]

    def __call__(self, df_in):
        sentences = self.sentences(df_in)
        new = [s for s in dict.fromkeys(sentences) if s not in self._cache]
        if new:
            if len(self._cache) + len(new) > 200_000:
                self._cache.clear()
            predict = self.classify if self.model_class == "GlycoBERT" else self.generate
            self._cache.update(zip(new, predict(new)))
        return [self._cache[s] for s in sentences]

    def _batches(self, sentences, size):
        # Sentences of similar length together, so batches pad little; results go back in input order
        order = sorted(range(len(sentences)), key = lambda i: len(sentences[i].split()))
        for start in range(0, len(order), size):
            yield order[start:start + size]

    def classify(self, sentences):
        """glycobert_inference: the softmax over the classes, top 25"""
        import torch
        results = [None] * len(sentences)
        with torch.inference_mode():
            for rows in self._batches(sentences, self.batch_size):
                ids, mask = self.tokenizer.batch([sentences[i] for i in rows])
                logits = self.model(input_ids = ids.to(self.device), attention_mask = mask.to(self.device)).logits.float()
                conf, top = torch.topk(torch.softmax(logits, dim = 1), min(self.top_k, logits.shape[1]), dim = 1)
                for i, c, t in zip(rows, conf.cpu().tolist(), top.cpu().tolist()):
                    results[i] = [(self.glycans[j], p) for j, p in zip(t, c)]
        return results

    def generate(self, sentences):
        """glycobart_inference: 32 beams, decoded as glycoTrans decodes them, each with the probability of its words"""
        import torch
        results = [None] * len(sentences)
        returned = self.generation["num_return_sequences"]
        with torch.inference_mode():
            for rows in self._batches(sentences, self.generation_batch_size):
                ids, mask = self.tokenizer.batch([sentences[i] for i in rows])
                ids, mask = ids.to(self.device), mask.to(self.device)
                sequences = self.model.generate(input_ids = ids, attention_mask = mask, **self.generation)
                log_probs = self.sequence_log_probs(ids, mask, sequences, returned).tolist()
                sequences = sequences.tolist()
                for k, i in enumerate(rows):
                    ranked = []
                    for seq, log_prob in zip(sequences[k * returned:(k + 1) * returned], log_probs[k * returned:(k + 1) * returned]):
                        glycan = convert_to_iupac(self.tokenizer.decode(seq))
                        if glycan:
                            ranked += [(g, math.exp(log_prob)) for g in remove_glycans([glycan])]
                    results[i] = ranked
        return results

    def sequence_log_probs(self, ids, mask, sequences, returned, chunk = 32):
        """log P(words | spectrum) of each generated sequence: its words up to and including its end word (generate's sequences
        start with the decoder start word, which is given, not generated)"""
        import torch
        encoder = self.model.get_encoder()(input_ids = ids, attention_mask = mask).last_hidden_state
        out = []
        for start in range(0, len(sequences), chunk):
            seq = sequences[start:start + chunk]
            rows = torch.arange(start, start + len(seq), device = seq.device) // returned
            logits = self.model(attention_mask = mask[rows], encoder_outputs = (encoder[rows],), decoder_input_ids = seq[:, :-1]).logits
            target = seq[:, 1:]
            word = torch.log_softmax(logits.float(), dim = -1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
            is_end = (target == self.tokenizer.end_id).long()
            # Words up to and including the first end word (generate pads the shorter beams after theirs)
            scored = (is_end.cumsum(1) - is_end) == 0
            out.append((word * scored).sum(1))
        return torch.cat(out)


# ============================================================
# Model folders
# ============================================================

def model_folder(path):
    """The GlycoTrans model folder of a path (the folder, or a file in it), None for anything else"""
    path = Path(path).expanduser()
    if path.is_dir():
        return path if (path / MODEL_FILE).is_file() else None
    return path.parent if path.is_file() and (path.parent / MODEL_FILE).is_file() else None


def read_info(folder):
    """glycotrans_model.json of a model folder, checked"""
    folder = Path(folder)
    info = json.loads((folder / MODEL_FILE).read_text(encoding = "utf-8"))
    missing = {"model", "seed", "epoch", "batch_size", "vocab", "glycans", "sentence", "dataset", "split"} - set(info)
    if missing:
        raise ValueError(f"{folder / MODEL_FILE} lacks {sorted(missing)}: train with the glycotrans repository's training scripts on "
                         "the corpus of training/prepare_candycrunch_corpus.py")
    if info["model"] not in MODEL_CLASSES:
        raise ValueError(f"{folder}: unsupported model {info['model']!r}")
    if info["sentence"] != SENTENCE:
        raise ValueError(f"{folder}: trained on MS sentences {info['sentence']!r}; this adapter writes {SENTENCE!r}")
    if not any((folder / name).is_file() for name in WEIGHT_FILES):
        raise ValueError(f"{folder}: no model weights ({', '.join(WEIGHT_FILES[:2])})")
    return info


def checkpoint_name(info):
    """A CandyCrunch-style checkpoint name, <setting>_SD<seed>_<dataset> (evaluate_models.checkpoint_identity); the setting ends, as
    CandyCrunch's, with how the training spectra were resampled: avg (member re-pooling) or fixed (the pooled spectra)"""
    return (f"{info['model']}_E{info['epoch']}_B{info['batch_size']}_{info['split']}_{info.get('resample', 'fixed')}"
            f"_SD{info['seed']}_{info['dataset']}")


def write_checkpoint_file(folder, info = None):
    """A small .pt in the model folder named like a CandyCrunch checkpoint, which stands for the folder in evaluate_models.py's
    sweep and leaderboard: its fingerprint changes with the weights. Rewritten only when they change; returns its path"""
    import torch
    folder = Path(folder)
    info = info or read_info(folder)
    weights = {name: [p.stat().st_size, p.stat().st_mtime_ns] for name in WEIGHT_FILES if (p := folder / name).is_file()}
    # model_type, loss_function and training_args are what tests/leaderboard.py reads from a checkpoint
    content = {"glycotrans_model": info, "weights": weights, "model_class": info["model"], "model_type": info["model"],
               "loss_function": "cross_entropy",
               "training_args": {"model": info["model"], "current_seed": info["seed"], "epochs": info["epoch"],
                                 "batch_size": info["batch_size"], "lr": info.get("learning_rate")}}
    path = folder / f"{checkpoint_name(info)}.pt"
    for other in folder.glob("*.pt"):
        if other != path and _is_checkpoint_file(other):
            other.unlink()
    if not path.is_file() or not _is_checkpoint_file(path) or torch.load(path, map_location = "cpu", weights_only = True) != content:
        temporary = path.with_name(path.name + ".tmp")
        torch.save(content, temporary)
        temporary.replace(path)
    return path


def _is_checkpoint_file(path):
    import torch
    if path.stat().st_size > 1_000_000:
        return False
    try:
        content = torch.load(path, map_location = "cpu", weights_only = True)
    except Exception:
        return False
    return isinstance(content, dict) and "glycotrans_model" in content


def load_glycotrans_model(path, device = None, temperature = 1.15):
    """load_checkpoint's keyword arguments for wrap_inference (model, glycans, bin_num, comp_vector_order, temperature) from a
    GlycoTrans model folder; model is a GlycoTransModel, glycans the glycans it was trained on (wrap_inference writes the
    model's structures like them); temperature only applies to CandyCrunch models"""
    import torch
    from transformers import BartForConditionalGeneration, BertForSequenceClassification
    from candycrunch import prediction

    folder = model_folder(path)
    if folder is None:
        raise ValueError(f"No GlycoTrans model folder ({MODEL_FILE}) at {path}")
    info = read_info(folder)
    model_class = info["model"]
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = (BertForSequenceClassification if model_class == "GlycoBERT" else BartForConditionalGeneration).from_pretrained(folder)
    model = model.to(device).eval()
    tokenizer = Tokenizer((folder / info["vocab"]).read_text(encoding = "utf-8").splitlines(), model_class, info.get("max_seq_length", 512))
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError(f"{folder}: the vocabulary has {tokenizer.vocab_size} words, the model {model.config.vocab_size}")
    with open(folder / info["glycans"], "rb") as file:
        glycans = list(pickle.load(file))
    if model_class == "GlycoBERT" and len(glycans) != model.config.num_labels:
        raise ValueError(f"{folder}: {len(glycans)} glycans for {model.config.num_labels} classes")
    return {"model": GlycoTransModel(model_class, model, tokenizer, glycans, device, info), "glycans": glycans,
            "bin_num": prediction.bin_num, "comp_vector_order": list(prediction.comp_vector_order), "temperature": float(temperature)}


# ============================================================
# Runtime hooks
# ============================================================

def _load_checkpoint(original):
    @functools.wraps(original)
    def load_checkpoint(model_path, device = None, temperature = 1.15):
        if model_folder(model_path) is not None:
            return load_glycotrans_model(model_path, device = device, temperature = temperature)
        return original(model_path, device = device, temperature = temperature)
    load_checkpoint._glycotrans_original = original
    return load_checkpoint


def _process_for_inference(original):
    signature = inspect.signature(original)

    @functools.wraps(original)
    def process_for_inference(*args, **kwargs):
        arguments = signature.bind(*args, **kwargs)
        arguments.apply_defaults()
        keep_inputs = arguments.arguments["keep_inputs"]
        arguments.arguments["keep_inputs"] = True
        batches, df = original(*arguments.args, **arguments.kwargs)
        first = df.drop_duplicates("input_id")
        if not np.array_equal(first["input_id"].to_numpy(), np.arange(len(first))):
            raise RuntimeError("process_for_inference's inputs are not in input_id order")
        # The run's settings as the model's batches code them (mode, LC, modification, trap: one code per run)
        codes = {}
        for name, column in (("mode", 4), ("lc", 5), ("modification", 6), ("trap", 7)):
            values = np.unique(np.concatenate([batch[column] for batch in batches])) if batches else np.array([0])
            if len(values) != 1:
                raise RuntimeError(f"Several {name} codes in one run: {values}")
            codes[name] = int(values[0])
        key = next(_KEYS)
        _INPUTS[key] = {"spec_id": first["spec_id"].to_numpy(), "mz": first.index.to_numpy(), "RT2": first["RT2"].to_numpy(),
                        "glycan_type": first["glycan_type"].to_numpy(), "codes": codes}
        while len(_INPUTS) > 64:
            _INPUTS.popitem(last = False)
        if not keep_inputs:
            df = df.drop(columns = ["binned_intensities", "mz_remainder", "RT2", "glycan_type"])
        df.attrs[INPUTS_ATTR] = key
        return batches, df

    process_for_inference._glycotrans_original = original
    return process_for_inference


@contextmanager
def glycotrans_hooks():
    """Let load_checkpoint (and use_checkpoint) take GlycoTrans model folders and give GlycoTransModel the RT2 and glycan type of
    each input; both functions are restored on exit"""
    from candycrunch import checkpoint, prediction

    with ExitStack() as cleanup:
        for module, name, wrapper in ((checkpoint, "load_checkpoint", _load_checkpoint),
                                      (prediction, "process_for_inference", _process_for_inference)):
            function = getattr(module, name)
            if hasattr(function, "_glycotrans_original"):
                continue
            cleanup.callback(setattr, module, name, function)
            setattr(module, name, wrapper(function))
        yield


# ============================================================
# pytest plugin (-p glycotrans_adapter, with -p candycrunch.checkpoint_plugin)
# ============================================================

@pytest.hookimpl(tryfirst = True)
def pytest_configure(config):
    # Before the checkpoint plugin selects the checkpoint
    model_path = config.getoption("--checkpoint", default = None)
    if not model_path or model_folder(Path(config.invocation_params.dir) / Path(model_path).expanduser()) is None:
        return
    cleanup = ExitStack()
    config.add_cleanup(cleanup.close)
    cleanup.enter_context(glycotrans_hooks())


def pytest_report_header(config):
    model_path = config.getoption("--checkpoint", default = None)
    folder = model_folder(Path(config.invocation_params.dir) / Path(model_path).expanduser()) if model_path else None
    if folder is not None:
        info = json.loads((folder / MODEL_FILE).read_text(encoding = "utf-8"))
        return f"GlycoTrans model: {info.get('model')}, seed {info.get('seed')}, epoch {info.get('epoch')} ({folder})"
