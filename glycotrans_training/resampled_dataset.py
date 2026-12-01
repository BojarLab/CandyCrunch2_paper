"""CandyCrunch's member re-pooling (training_utils.ResampledDataset, --resample-dataset avg) for GlycoBERT and GlycoBART training.

Each input of CandyCrunch's training table is a pooled spectrum: the MS2 spectra (members) of one precursor merged into peak_d.
CandyCrunch's ResampledDataset re-pools a random subset of an input's members each time the input is drawn; inputs with fewer than
two members keep their pooled spectrum. This does the same for the MS sentences of prepare_glycotrans_corpus.py.

The table keeps the members only in CandyCrunch's 2048 bins (member_inputs: per bin of about 1.45 Da the summed intensity of the
member's peaks), not as peaks. A re-pooled spectrum is therefore the pooled peak_d, at its full m/z resolution, with the peaks of each
2048-bin scaled by the picked members' share of that bin's intensity (peaks outside the bins, or in a bin no member has, by the picked
members' share of the members). All members give back peak_d, and a bin no picked member has drops out; within a bin, the peaks keep
peak_d's ratios. The sentence is then made as for the fixed corpus (GenerateMSCorpus' process_peak_d: peaks above 0.1% of the total,
most intense first, as 0.3 Da m/z words) after the same nine words, and tokenized as the authors' tokenizers encode (start word, words,
end word, cut or padded to max_seq_length).

prepare_glycotrans_corpus.py writes resample_inputs.pkl (build_inputs) beside each corpus; the training scripts read it with
ResampledSentences and train on ResampledGlycoBertData or ResampledGlycoBartData.
"""

import ast
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers.models.bart.modeling_bart import shift_tokens_right

VERSION = 1
THRESHOLD = 0.001
MZ_BIN_EDGES = np.arange(39.714, 3000 + 0.3, 0.3)
# CandyCrunch's 2048 bins, as pipeline_labels.run_inputs bins the members (prediction.bin_intensities)
NUM_BINS = 2048
STEP = (3000 - 39.714) / (NUM_BINS - 1)
FRAMES = np.array([39.714 + STEP * i for i in range(NUM_BINS)])


def candycrunch_bins(mzs):
    """The 2048-bin of each m/z as prediction.bin_intensities places it (float32 m/z), -1 outside the binned range"""
    mzs = np.asarray(mzs, dtype = np.float32)
    bins = np.digitize(mzs, FRAMES, right = True) - 1
    return np.where((mzs > FRAMES[0]) & (mzs <= FRAMES[-1]), bins, -1).astype(np.int16)


def build_inputs(peak_ds, member_lists, prefixes, full_words):
    """The resampling inputs of a corpus, one per sentence: the nine words before the peaks (prefixes), the fixed sentence's peak
    words as 0.3 Da bin numbers (full_words: lists of 'mz<k>'), the pooled peaks (peak_ds) and the members (member_lists: per
    input a list of float32 arrays of rows bin, intensity, m/z remainder, or nothing). Peak lists and member lists shared by
    inputs (the rows of one spectrum's candidate compositions) are stored once"""
    n = len(prefixes)
    data = {"version": VERSION, "prefix": list(prefixes),
            "peak_first": np.zeros(n, np.int64), "peak_count": np.zeros(n, np.int64),
            "member_first": np.zeros(n, np.int64), "member_count": np.zeros(n, np.int64),
            "word_first": np.zeros(n, np.int64), "word_count": np.zeros(n, np.int64)}
    peak_words, peak_bins, peak_intensities, peaks_seen, n_peaks = [], [], [], {}, 0
    member_bins, member_intensities, member_first, member_count, members_seen, n_members, n_member_bins = [], [], [], [], {}, 0, 0
    words, n_words = [], 0
    # Objects made here stay referenced, so that no later one gets the id of one gone (ids tell shared lists apart)
    made = []
    for i, (peak_d, members, fixed) in enumerate(zip(peak_ds, member_lists, full_words)):
        if not isinstance(peak_d, dict):
            # A str in glycoTrans' dataset.xlsx (as process_peak_d reads it); nothing for a missing one
            peak_d = ast.literal_eval(peak_d) if isinstance(peak_d, str) else {}
            made.append(peak_d)
        if id(peak_d) not in peaks_seen:
            mzs = np.fromiter(peak_d.keys(), dtype = np.float64, count = len(peak_d))
            peak_words.append(np.digitize(mzs, MZ_BIN_EDGES).astype(np.int32))
            peak_bins.append(candycrunch_bins(mzs))
            peak_intensities.append(np.fromiter(peak_d.values(), dtype = np.float64, count = len(peak_d)))
            peaks_seen[id(peak_d)] = (n_peaks, len(mzs))
            n_peaks += len(mzs)
        data["peak_first"][i], data["peak_count"][i] = peaks_seen[id(peak_d)]
        if not isinstance(members, (list, tuple)):
            members = list(members) if isinstance(members, np.ndarray) and members.dtype == object else []
            made.append(members)
        if id(members) not in members_seen:
            first = n_members
            for member in members:
                member = np.asarray(member)
                member_bins.append(member[0].astype(np.int16))
                member_intensities.append(member[1].astype(np.float32))
                member_first.append(n_member_bins)
                member_count.append(member.shape[1])
                n_member_bins += member.shape[1]
                n_members += 1
            members_seen[id(members)] = (first, len(members))
        data["member_first"][i], data["member_count"][i] = members_seen[id(members)]
        fixed = np.array([int(word[2:]) for word in fixed], dtype = np.int32)
        words.append(fixed)
        data["word_first"][i], data["word_count"][i] = n_words, len(fixed)
        n_words += len(fixed)

    def flat(chunks, dtype):
        return np.concatenate(chunks).astype(dtype) if chunks else np.zeros(0, dtype)

    data.update(peak_word = flat(peak_words, np.int32), peak_bin = flat(peak_bins, np.int16), peak_intensity = flat(peak_intensities, np.float64),
                member_bin = flat(member_bins, np.int16), member_intensity = flat(member_intensities, np.float32),
                member_bin_first = np.array(member_first, np.int64), member_bin_count = np.array(member_count, np.int64),
                word = flat(words, np.int32))
    return data


def select_inputs(data, rows):
    """The resampling inputs of the given rows, in their order (the shared arrays are kept)"""
    rows = np.asarray(rows)
    out = dict(data)
    out["prefix"] = [data["prefix"][r] for r in rows]
    for key in ("peak_first", "peak_count", "member_first", "member_count", "word_first", "word_count"):
        out[key] = data[key][rows]
    return out


class ResampledSentences:
    """The resampling inputs of a corpus, tokenized with the authors' tokenizer (GlycoBertTokenizer or GlycoBartTokenizer)"""

    def __init__(self, data, tokenizer):
        if data.get("version") != VERSION:
            raise ValueError("resample_inputs.pkl of another version: run glycotrans_training/prepare_glycotrans_corpus.py again")
        self.__dict__.update({key: value for key, value in data.items() if key != "prefix"})
        vocab, special = tokenizer.vocab, tokenizer.special_tokens
        unk = vocab[special['unk_token']]
        # [CLS] ... [SEP] for GlycoBERT, <s> ... </s> for GlycoBART, as their encode
        start, end = ('cls_token', 'sep_token') if 'bos_token' not in special else ('bos_token', 'eos_token')
        self.start, self.end, self.pad = vocab[special[start]], vocab[special[end]], vocab[special['pad_token']]
        self.max_seq_length = tokenizer.max_seq_length
        self.prefix_ids = [np.array([vocab.get(word, unk) for word in prefix.split()], dtype = np.int64) for prefix in data["prefix"]]
        self.mz_ids = np.array([vocab.get(f'mz{k}', unk) for k in range(len(MZ_BIN_EDGES) + 1)], dtype = np.int64)

    def __len__(self):
        return len(self.prefix_ids)

    def members(self, index):
        return list(range(self.member_first[index], self.member_first[index] + self.member_count[index]))

    def fixed_words(self, index):
        """The fixed corpus' peak words: of the pooled spectrum, as process_peak_d made them"""
        return self.word[self.word_first[index]:self.word_first[index] + self.word_count[index]]

    def _bin_intensities(self, members):
        starts, counts = self.member_bin_first[members], self.member_bin_count[members]
        positions = np.concatenate([np.arange(s, s + c) for s, c in zip(starts, counts)]) if len(members) else np.zeros(0, np.int64)
        return np.bincount(self.member_bin[positions].astype(np.int64), weights = self.member_intensity[positions], minlength = NUM_BINS)

    def repooled_words(self, index, pick):
        """The peak words of the pooled spectrum re-pooled from the picked members"""
        members = self.members(index)
        first, count = self.peak_first[index], self.peak_count[index]
        intensities = self.peak_intensity[first:first + count]
        bins, words = self.peak_bin[first:first + count], self.peak_word[first:first + count]
        total, picked = self._bin_intensities(members), self._bin_intensities(pick)
        scale = np.full(count, len(pick) / len(members))
        binned = bins >= 0
        covered = np.zeros(count, bool)
        covered[binned] = total[bins[binned]] > 0
        scale[covered] = picked[bins[covered]] / total[bins[covered]]
        intensities = intensities * scale
        intensity_sum = intensities.sum()
        if not intensity_sum > 0:
            return words[:0]
        normalized = intensities / intensity_sum
        keep = normalized > THRESHOLD
        # Most intense first; ties keep peak_d's order, as process_peak_d's sort
        order = np.argsort(-normalized[keep], kind = 'stable')
        return words[keep][order]

    def draw(self, index):
        """The words of one draw of the input, as ResampledDataset draws it (avg)"""
        members = self.members(index)
        if len(members) < 2:
            return self.fixed_words(index)
        pick = random.sample(list(members), random.randint(1, len(members)))
        if len(pick) == len(members):
            return self.fixed_words(index)
        return self.repooled_words(index, pick)

    def encode(self, index, words):
        """token_ids and attention_mask, as the authors' tokenizer encodes the sentence"""
        ids = np.concatenate(([self.start], self.prefix_ids[index], self.mz_ids[words], [self.end]))[:self.max_seq_length]
        token_ids = np.full(self.max_seq_length, self.pad, dtype = np.int64)
        attention_mask = np.zeros(self.max_seq_length, dtype = np.int64)
        token_ids[:len(ids)], attention_mask[:len(ids)] = ids, 1
        return torch.from_numpy(token_ids), torch.from_numpy(attention_mask)


class ResampledGlycoBertData(Dataset):
    """TrainGlycoBertFull's TensorDataset(input_ids, attention_masks, labels), with each draw's input re-pooled"""

    def __init__(self, sentences, labels):
        self.sentences, self.labels = sentences, labels

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, index):
        return (*self.sentences.encode(index, self.sentences.draw(index)), self.labels[index])


class ResampledGlycoBartData(Dataset):
    """glycoTrans' GlycanTranslationData, with each draw's input re-pooled (the targets are output_corpus.pt's)"""

    def __init__(self, sentences, output_corpus, pad_token_id, eos_token_id):
        self.sentences = sentences
        self.output_ids = output_corpus["token_ids"]
        self.output_attention_masks = output_corpus["attention_mask"]
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        input_ids, attention_mask = self.sentences.encode(idx, self.sentences.draw(idx))
        # As GlycanTranslationData
        output_ids_for_idx = self.output_ids[idx]
        if len(output_ids_for_idx.shape) == 1:
            output_ids_for_idx = output_ids_for_idx.unsqueeze(0)
        decoder_input_ids = shift_tokens_right(output_ids_for_idx, self.pad_token_id, self.eos_token_id).squeeze(0)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": self.output_attention_masks[idx],
            "labels": self.output_ids[idx]
        }
