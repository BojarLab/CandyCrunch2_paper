# CandyCrunch2_paper
Code, data, and reproducible analyses accompanying the CandyCrunch2 paper.

## Repository layout

| Folder / file | Contents |
|---|---|
| `Final_Data/` | Labelled (`full<date>.pkl`) and unlabelled pretraining (`Prefull<date>*.pkl`) model inputs |
| `build_training_pickles.py` | Builds the run-level train/validation split in `splits/` from `Final_Data/` |
| `splits/prepared_datasets_<dataset>/` | Training and validation inputs of all models |
| `candycrunch_training/` | CandyCrunch training (`training_script.py`), contrastive pretraining, losses, the model definitions the checkpoints were trained with, and the checkpoint plugin used for scoring |
| `glycotrans_training/` | GlycoBERT and GlycoBART training on the same split (see below) |
| `trained_models/` | Trained models: `CandyCrunch_*.pt`, `glycobert_models/`, `glycobart_models/` |
| `tests/` | Evaluation: `evaluate_models.py` (CandyCrunch checkpoints), `evaluate_GlycoTrans_models.py` with `glycotrans_adapter.py` (GlycoBERT/GlycoBART), test runs in `tests/data/` |
| `Results/` | Benchmark scores per model setting (`<setting>.csv`, one row per test set, format and seed), the plotting scripts, and `results_report.ipynb`, the notebook that reports them |

Inference runs on CandyCrunch and glycowork from PyPI (`requirements.txt`, `environment.yml`); the CandyCrunch checkpoints in
`trained_models/` load with CandyCrunch's own `candycrunch.checkpoint.load_checkpoint`. All scripts resolve their default paths
from their own location, so they can be run from any folder. `Final_Data/`, `splits/`, `trained_models/` and the raw test files
are too large for git (`.gitignore`) and are on Zenodo (see [Data and trained models](#data-and-trained-models-zenodo)); the
GlycoTrans corpora are rebuilt from the split.

Training writes each model's metrics (`trained_models/metrics/`: a JSON of the per-epoch scores and a loss/accuracy plot); a model
with a mixture-of-experts classifier (MoC) also gets the clustered heatmap of its classifier routing for every epoch
(`trained_models/metrics/CandyCrunch_routing_<setting>/`).

## Data and trained models (Zenodo)

The data, the train/validation split, the trained models and the raw test runs are too large for git. They are on Zenodo:
**DOI: [10.5281/zenodo.XXXXXXX](https://doi.org/10.5281/zenodo.XXXXXXX)** <!-- TODO: replace XXXXXXX with the Zenodo record's number -->

| Archive | Unpacks to | Contents | Needed to |
|---|---|---|---|
| `Final_Data.zip` | `Final_Data/` | `full20261109.pkl` (labelled training spectra) and `Prefull20261109_score10.pkl` (pretraining spectra) | rebuild the split, pretrain |
| `splits.zip` | `splits/prepared_datasets_full20261109/` | the train/validation split every model was trained on | train any model |
| `trained_models.zip` | `trained_models/` | the 40 CandyCrunch checkpoints, GlycoBERT and GlycoBART | score the released models |
| `tests_data.zip` | `tests/data/` | the raw test runs (mzML, raw, xlsx) beside their ground-truth tables (`df_mz_*.csv`, already in git) | score any model |

Download the archives and unpack each at the repository root, which puts the folders in place:

```bash
cd CandyCrunch2_paper
RECORD=XXXXXXX   # the number at the end of the Zenodo DOI
for archive in Final_Data splits trained_models tests_data; do
    curl -L -o "$archive.zip" "https://zenodo.org/records/$RECORD/files/$archive.zip?download=1"
    unzip -n "$archive.zip"   # -n keeps the files already there, such as the df_mz_*.csv tables from git
done
```

What each step needs:

- **The paper's figures and statistics** (`Results/results_report.ipynb`, `Results/plot_model_metrics.py`): nothing to download;
  they read `Results/*.csv`, which are in git.
- **Scoring the released models**: `trained_models/` and `tests/data/`. Writing the scores to a folder of their own keeps the
  paper's beside them for comparison (`Results/reproduced/` is not tracked by git):

  ```bash
  python tests/evaluate_models.py --output-dir Results/reproduced
  python tests/evaluate_GlycoTrans_models.py --output-dir Results/reproduced
  ```

  The notebook reports them with `SCORES_DIR = RESULTS_DIR / "reproduced"`.
- **Retraining** (see [Training the CandyCrunch models](#training-the-candycrunch-models)): `splits/` and, for the pretrained
  settings, `Final_Data/Prefull20261109_score10.pkl`. `Final_Data/full20261109.pkl` is needed only to rebuild the split with
  `build_training_pickles.py` (it draws the same split, with `random_state = 42`).

## Workflow

```bash
python build_training_pickles.py                      # Final_Data/ -> splits/prepared_datasets_full20261109/
python candycrunch_training/training_script.py --dataset full20261109 --split GShS ...   # -> trained_models/ (see below)
python tests/evaluate_models.py                       # scores trained_models/CandyCrunch_*.pt -> Results/
python tests/evaluate_GlycoTrans_models.py            # scores trained_models/glycobert_models, glycobart_models -> Results/
python Results/plot_model_metrics.py                  # Results/model_metrics.png
```

`Results/results_report.ipynb` then reports the scores in tables, statistical tests and figures (see [Results report](#results-report)).

Each checkpoint keeps the full argument list it was trained with (`training_args`).

## Training the CandyCrunch models

`trained_models/` holds eight CandyCrunch settings, each trained with five seeds (42, 123, 456, 789, 999). The commands below
retrain them, one setting per command. Run them from the repository root, after `build_training_pickles.py` has written
`splits/prepared_datasets_full20261109/`:

```bash
# The settings all eight share
train() { python candycrunch_training/training_script.py --dataset full20261109 --split GShS --no-candidate-sets --no-test-after-training "$@"; }

# CNN_ShCl_GShS_CMLOSS_NoCS_avg
train --model CNN
# CNN_ShCl_GShS_CMLOSS_NoCS_UnsupConPtE10T0.1_avg
train --model CNN --unsup-pretraining True
# CNN2_ShCl_<CNN2>_CELOSS_NoCS_avg
train --model CNN2 --loss_function cross_entropy
# CNN2_ShCl_<CNN2>_CELOSS_NoCS_UnsupConPtE10T0.1_avg
train --model CNN2 --loss_function cross_entropy --unsup-pretraining True
# CNN2_MoC10K4W0.1_<CNN2>_CELOSS_NoCS_avg
train --model CNN2 --loss_function cross_entropy --classifier_moe --classifier_num_experts 10 --classifier_top_k 4 --classifier_moe_aux_loss_weight 0.1
# CNN2_MoC10K4W0.1_<CNN2>_CELOSS_NoCS_UnsupConPtE10T0.1_avg
train --model CNN2 --loss_function cross_entropy --classifier_moe --classifier_num_experts 10 --classifier_top_k 4 --classifier_moe_aux_loss_weight 0.1 --unsup-pretraining True
# CNN2_MoC10K4W0.1S_<CNN2>_CELOSS_NoCS_avg
train --model CNN2 --loss_function cross_entropy --classifier_moe --classifier_num_experts 10 --classifier_top_k 4 --classifier_moe_aux_loss_weight 0.1 --classifier_shared_expert
# CNN2_MoC10K4W0.1S_<CNN2>_CELOSS_NoCS_UnsupConPtE10T0.1_avg
train --model CNN2 --loss_function cross_entropy --classifier_moe --classifier_num_experts 10 --classifier_top_k 4 --classifier_moe_aux_loss_weight 0.1 --classifier_shared_expert --unsup-pretraining True
```

`<CNN2>` stands for `GShS_HD1024_N(layer)_ACT(leaky_relu)_EACT(leaky_relu)_RU6D(Pw)CH64SE(F)`. Each command trains the five seeds one
after another and saves `trained_models/CandyCrunch_<setting>_SD<seed>_full20261109.pt`, the name of the released model; add
`--random_seeds 42` to train one seed. Everything not on the command line is the script's default, which is what the released
models were trained with (the commands reproduce the `training_args` of their checkpoints): batch size 256, at most 30 epochs with
early stopping after 6 epochs without a lower validation loss, and SAM over AdamW at learning rate 1e-4. Training uses the GPU when
there is one.

> **Training replaces the released models:** it writes the same file names in `trained_models/`. Copy the folder first to keep them.

What the parts of a setting name mean:

| Part | Meaning | Flag |
|---|---|---|
| `CNN`, `CNN2` | CandyCrunch's original model, or CNN2 | `--model` |
| `ShCl` | a single classifier head | default |
| `MoC10K4W0.1` | a mixture-of-experts classifier: 10 experts, 4 used per spectrum, load-balancing loss weight 0.1 | `--classifier_moe --classifier_num_experts 10 --classifier_top_k 4 --classifier_moe_aux_loss_weight 0.1` |
| `S` after `MoC10K4W0.1` | plus a shared expert that every spectrum uses | `--classifier_shared_expert` |
| `GShS` | the train/validation split | `--split` |
| `HD1024_N(layer)_ACT(leaky_relu)_EACT(leaky_relu)_RU6D(Pw)CH64SE(F)` | CNN2's architecture: hidden size 1024, layer norm, leaky ReLU in the encoder and head, 6 residual blocks with dilations 1 to 32, 64 channels, no squeeze-and-excitation | defaults |
| `CMLOSS`, `CELOSS` | the fine-tuning loss: CandyCrunch's loss (cross-entropy plus penalties for probability on glycans structurally or compositionally far from the true one), or plain cross-entropy | `--loss_function` |
| `NoCS` | every spectrum has one target class (no candidate sets for ambiguous labels) | `--no-candidate-sets` |
| `UnsupConPtE10T0.1` | before fine-tuning, the encoder is pretrained without labels for 10 epochs (contrastive loss, temperature 0.1) on the spectra in `Final_Data/Prefull20261109_score10.pkl` | `--unsup-pretraining True` |
| `avg` | training spectra are re-pooled from their member spectra in every epoch | default (`--resample-dataset avg`) |
| `SD<seed>`, `full20261109` | the random seed and the dataset | `--random_seeds`, `--dataset` |

Besides the checkpoints, training writes each model's metrics to `trained_models/metrics/` (with the classifier-routing heatmaps of
the MoC models), and the pretraining settings save their pretrained encoder, with its metrics, in `trained_models/pretrained/`.

The commands only train (`--no-test-after-training`). Then score the new checkpoints:

```bash
python tests/evaluate_models.py   # re-scores the checkpoints that changed since it last scored them -> Results/<setting>.csv, model_metrics.png
```

## Results report

`Results/results_report.ipynb` reports the scores in `Results/`, with figures drawn by
[viscose](https://github.com/BojarLab/viscose), BojarLab's plotting library (installed with candycrunch and glycowork). It needs
no download. Open it with Jupyter, VS Code or PyCharm in the repository's environment (`ipykernel` is in `requirements.txt`) and
run all cells. Its tests and bar charts are `plot_model_metrics.py`'s own functions, so its numbers are the scripts'. It shows:

1. The score files, and every model's mean ± SD across seeds for F1, precision, recall and the three error counts.
2. The bar charts of `plot_model_metrics.py` and `plot_model_errors.py`.
3. Every training seed's scores for the eight CandyCrunch settings.
4. Every model tested against CNN(2024): Welch's t-test on the seed means, a paired t-test by seed, and a Wilcoxon signed-rank
   test over the test sets, with Holm's correction over F1, precision and recall.
5. The ablations (pretraining, encoder, MoE head, shared expert) as a forest plot of the F1 change.
6. Each test set: every model's F1 change against CNN(2024), CandyCrunch2's change per test set, and that change with each test
   set left out.
7. F1 by glycan class (from `tests/test_CandyCrunch.py`) and by input format.
8. A short summary generated from the tables.

Figures (PNG and PDF) go to `Results/figures/`, tables (CSV) to `Results/tables/`. To report a re-run, set
`SCORES_DIR = RESULTS_DIR / "reproduced"` in the first code cell; its figures and tables then go to `Results/reproduced/`.

## GlycoTrans training pipeline

`glycotrans_training/` trains the glycoTrans models GlycoBERT and GlycoBART ([Abtheen et al., bioRxiv 2025](https://doi.org/10.1101/2025.07.02.662857);
[github.com/CABSEL/glycotrans](https://github.com/CABSEL/glycotrans)) on CandyCrunch's training split, following the authors' workflow:
MS/MS corpus, tensors, training. `MSTokenizer.py` (used by the scripts) and `utils.py` (for reference) are the authors' code as
released in glycotrans 0.1.2.

The authors' Zenodo data [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15741423.svg)](https://doi.org/10.5281/zenodo.15741423)
is not used for training here; its `glycans_antennae.csv` only serves as a reference for `create_antennae.py` (`--reference-csv`).

### 1. Antennae (GlycoBART targets)

```bash
python glycotrans_training/create_antennae.py
```

Writes `glycotrans_training/glycans_antennae_generated.csv` from the training glycans in `splits/prepared_datasets_full20261109/glycans.pkl`.

### 2. MS/MS corpus and tensors

```bash
python glycotrans_training/prepare_glycotrans_corpus.py
```

Does the work of the authors' `GenerateMSCorpus.ipynb` and `PrepareTensors.ipynb` on `splits/prepared_datasets_full20261109/train_second_GShS.pkl`
and writes `glycotrans_training/corpus_glycobert/` and `glycotrans_training/corpus_glycobart/`.

### 3. Model training

#### GlycoBERT

```bash
python glycotrans_training/Training_GlycoBert.py [save_dir max_seq_length num_hidden_layers num_attention_heads hidden_size batch_size num_epochs [seeds]]
```

All arguments are optional: the defaults are the released GlycoBERT's settings with batch size 128, and the last epoch of each seed is saved to
`trained_models/glycobert_models/SD<seed>/output_e50`.

- `save_dir`: directory to save the trained model
- `max_seq_length`: maximum sequence length
- `num_hidden_layers`: number of hidden layers
- `num_attention_heads`: number of attention heads
- `hidden_size`: hidden layer size
- `batch_size`: training batch size
- `num_epochs`: number of training epochs
- `seeds`: comma-separated random seeds, one model each (e.g. `42,123,456,789,999`)

#### GlycoBART

```bash
python glycotrans_training/Training_GlycoBart.py [save_dir num_encoder_layers num_decoder_layers num_attention_heads dim_model batch_size num_epochs [seeds]]
```

All arguments are optional: the defaults are the released GlycoBART's settings with batch size 64, and the last epoch of each seed is saved to
`trained_models/glycobart_models/SD<seed>/epoch_30`.

- `save_dir`: directory to save the trained model
- `num_encoder_layers`: number of encoder layers
- `num_decoder_layers`: number of decoder layers
- `num_attention_heads`: number of attention heads
- `dim_model`: dimension of layers and pooler layer
- `batch_size`: training batch size
- `num_epochs`: number of training epochs
- `seeds`: comma-separated random seeds, one model each

### 4. Evaluation

```bash
python tests/evaluate_GlycoTrans_models.py
```

Scores every model folder under `trained_models/` with CandyCrunch's accuracy test, on the same test runs, candidate compositions and
post-processing as the CandyCrunch checkpoints (through `tests/glycotrans_adapter.py`), and writes `Results/<setting>.csv`.
