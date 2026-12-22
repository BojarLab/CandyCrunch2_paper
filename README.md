# CandyCrunch2_paper
Code, data, and reproducible analyses accompanying the CandyCrunch2 paper.

## Repository layout


```bash
├── CandyCrunch2_paper/
│ ├── candycrunch_training/
│ ├── Final_Data/
│ ├── glycantrans_training/
│ ├── Results/
│ ├── splits/
│ ├── tests/
│ │ ├── data/
│ ├── trained_models/
│ ├──build_training_pickles.py
│ └── README.md
 ```
| Folder / file | Contents |
|---|---|
| `Final_Data/` | Labelled (`full<date>.pkl`) and unlabelled pretraining (`Prefull<date>*.pkl`) model inputs |
| `build_training_pickles.py` | Builds the run-level train/validation split in `splits/` from `Final_Data/` |
| `splits/prepared_datasets_<dataset>/` | Training and validation inputs of all models |
| `candycrunch_training/` | CandyCrunch training (`training_script.py`), contrastive pretraining, losses, the model definitions the checkpoints were trained with, and the checkpoint plugin used for scoring |
| `glycotrans_training/` | GlycoBERT and GlycoBART training on the same split (see below) |
| `trained_models/` | Trained models: `CandyCrunch_*.pt`, `glycobert_models/`, `glycobart_models/` |
| `tests/` | Evaluation: `evaluate_candycrunch_models.py` (CandyCrunch checkpoints), `evaluate_GlycoTrans_models.py` with `glycotrans_adapter.py` (GlycoBERT/GlycoBART), test runs in `tests/data/` |
| `Results/` | Evaluation results are saved here and results are reported in the results_report.ipynb|
| `Results/cc2_analyses.ipynb` | Every figure, statistic, and source-data workbook of the paper (see below) |
| `Results/fallback/` | What each of the notebook's analyses draws its figures and source data from |

## Figures and source data

`Results/cc2_analyses.ipynb` computes every figure of the paper with its statistics and source-data workbook, one cell per analysis. Run it from
`Results/`: each analysis draws from its file in `Results/fallback/`, so the whole notebook runs without the raw data and writes every figure (PDF
and PNG) and workbook to `Results/figures/`. Where the full inputs are on the machine (raw runs, benchmark predictions, training tables; their
locations are set in the notebook's setup cell or in a `local_paths.json` beside it), each analysis recomputes from them and rewrites its fallback.

## Environment

```bash
conda env create -f environment.yml # creates candycrunch2: Python 3.12, Linux
CONDA_CHANNEL_PRIORITY=flexible conda env create -f environment.yml # if the default channel priority is strict
conda activate candycrunch2
pip install -r requirements-dev.txt   # pytest and tabulate, to score the models (tests/)
```

## Data and trained models (Zenodo)

The data, the train/validation split, the trained models and the raw test runs are too large for git. They are on Zenodo:
**DOI: [10.5281/zenodo.XXXXXXX](https://doi.org/10.5281/zenodo.XXXXXXX)** <!-- TODO: replace XXXXXXX with the Zenodo record's number -->

| Archive | Unpacks to | Contents | Needed to |
|---|---|---|---|
| `Final_Data.zip` | `Final_Data/` | `full20261109.pkl` (labelled training spectra) and `Prefull20261109_score10.pkl` (pretraining spectra) | rebuild the split, pretrain |
| `splits.zip` | `splits/prepared_datasets_full20261109/` | the train/validation split every model was trained on | train any model |
| `trained_models.zip` | `trained_models/` | the 40 CandyCrunch checkpoints, GlycoBERT and GlycoBART | score the released models |
| `tests_data.zip` | `tests/data/` | the raw test runs (mzML, raw, xlsx) beside their ground-truth tables (`df_mz_*.csv`, already in git) | score any model |

Download the archives and unpack each at the repository root.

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

> **Training replaces the released models:** it writes the same file names in `trained_models/`. Copy the folder first to keep them.

What the parts of a setting name mean:

| Part | Meaning | Flag |
|---|---|---|
| `CNN`, `CNN2` | CandyCrunch's original model 2024 (CNN) and new CandyCrunch model 2027 (CNN2) | `--model` |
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

During MoC fine-tuning, `trained_models/metrics/CandyCrunch_routing_<setting_name>/` contains two Viscose heatmaps for each
training and validation epoch. Both use the same clustered order of routed experts. The shared expert has no routing weight.

- `<phase>_epoch<NN>.png` shows mean routing weights for the 50 most frequent glycan classes.
- `<phase>_epoch<NN>_specialization.png` shows how much each expert's mean weight differs from its overall mean in that phase,
  in percentage points. Pink indicates higher weight and teal indicates lower weight. Each section labels the largest increase
  for each expert among the groups shown. The plot includes all observed ion modes and derivatizations, the 20 most frequent
  compositions and the 20 most frequent motif groups. The matching CSV gives spectrum counts and mean weights for every observed group.
- `glycan_motifs.csv` maps each class ID to its glycan, composition and known glycowork motifs. A spectrum counts once for each
  matching motif, including possible matches for uncertain structures. Compositions pool the spectra of all their isomers.

These are routing preferences. A higher weight alone does not establish that an expert predicts that group more accurately.

The commands only train (`--no-test-after-training`). Then score the new checkpoints:

```bash
python tests/evaluate_candycrunch_models.py   # evaluate candycrunch models
```

## GlycoTrans training pipeline

`glycotrans_training/` trains the glycoTrans models GlycoBERT and GlycoBART ([Abtheen et al., bioRxiv 2025](https://doi.org/10.1101/2025.07.02.662857);
[github.com/CABSEL/glycotrans](https://github.com/CABSEL/glycotrans)) on CandyCrunch's training split, following the authors' workflow:
MS/MS corpus, tensors, training. `MSTokenizer.py` (used by the scripts) and `utils.py` (for reference) are the authors' code as
released in glycotrans 0.1.2.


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
python glycotrans_training/Training_GlycoBert.py
```

#### GlycoBART

```bash
python glycotrans_training/Training_GlycoBart.py [save_dir num_encoder_layers num_decoder_layers num_attention_heads dim_model batch_size num_epochs [seeds]]
```

All training arguments is same as original paper excpt the batch size is reduced for both models to fit our computational resurces

### 4. Evaluation

```bash
python tests/evaluate_GlycoTrans_models.py
```

All training hyperparameters are kept consistent with those reported in the original paper, except for the batch size, which is reduced for both models to accommodate our available computational resources.
