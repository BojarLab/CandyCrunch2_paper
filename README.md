# CandyCrunch2_paper
Code, data, and reproducible analyses accompanying the CandyCrunch2 paper.

## Repository layout

| Folder / file | Contents |
|---|---|
| `Final_Data/` | Labelled (`full<date>.pkl`) and unlabelled pretraining (`Prefull<date>*.pkl`) model inputs |
| `1-build_training_pickles.py` | Builds the run-level train/validation split in `splits/` from `Final_Data/` |
| `splits/prepared_datasets_<dataset>/` | Training and validation inputs of all models |
| `candycrunch_training/` | CandyCrunch training (`training_script.py`), contrastive pretraining, losses, the model definitions the checkpoints were trained with, and the checkpoint plugin used for scoring |
| `glycotrans_training/` | GlycoBERT and GlycoBART training on the same split (see below) |
| `trained_models/` | Trained models: `CandyCrunch_*.pt`, `glycobert_models/`, `glycobart_models/` |
| `tests/` | Evaluation: `evaluate_models.py` (CandyCrunch checkpoints), `evaluate_GlycoTrans_models.py` with `glycotrans_adapter.py` (GlycoBERT/GlycoBART), test runs in `tests/data/` |
| `Results/` | Benchmark scores per model setting (`<setting>.csv`, one row per test set, format and seed) and the plotting scripts |

Inference runs on CandyCrunch and glycowork from PyPI (`requirements.txt`, `environment.yml`); the CandyCrunch checkpoints in
`trained_models/` load with CandyCrunch's own `candycrunch.checkpoint.load_checkpoint`. All scripts resolve their default paths
from their own location, so they can be run from any folder. `Final_Data/`, `splits/`, `trained_models/`, the GlycoTrans corpora
and the raw test files are too large for git and are not tracked (`.gitignore`).

Training writes each model's metrics (`trained_models/metrics/`: a JSON of the per-epoch scores and a loss/accuracy plot); a model
with a mixture-of-experts classifier (MoC) also gets the clustered heatmap of its classifier routing for every epoch
(`trained_models/metrics/CandyCrunch_routing_<setting>/`).

## Workflow

```bash
python 1-build_training_pickles.py                    # Final_Data/ -> splits/prepared_datasets_full20261109/
python candycrunch_training/training_script.py --dataset full20261109 --split GShS ...   # -> trained_models/ (see below)
python tests/evaluate_models.py                       # scores trained_models/CandyCrunch_*.pt -> Results/
python tests/evaluate_GlycoTrans_models.py            # scores trained_models/glycobert_models, glycobart_models -> Results/
python Results/plot_model_metrics.py                  # Results/model_metrics.png
```

Each checkpoint keeps the full argument list it was trained with (`training_args`).

## Training the CandyCrunch models

`trained_models/` holds eight CandyCrunch settings, each trained with five seeds (42, 123, 456, 789, 999). The commands below
retrain them, one setting per command. Run them from the repository root, after `1-build_training_pickles.py` has written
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
