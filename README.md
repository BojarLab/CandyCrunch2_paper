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
python candycrunch_training/training_script.py --dataset full20261109 --split GShS --model CNN2 [options]   # -> trained_models/
python tests/evaluate_models.py                       # scores trained_models/CandyCrunch_*.pt -> Results/
python tests/evaluate_GlycoTrans_models.py            # scores trained_models/glycobert_models, glycobart_models -> Results/
python Results/plot_model_metrics.py                  # Results/model_metrics.png
```

Each checkpoint keeps the full argument list it was trained with (`training_args`).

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
