"""Evaluate trained GlycoBERT and GlycoBART models like CandyCrunch's checkpoints and add them to the benchmark plot.

Train in the glycotrans repository (training/prepare_candycrunch_corpus.py, then glycobert/TrainGlycoBertFull.py and
glycobart/TrainGlycoBartFull.py with the seeds), move the save folders (SD<seed>/output_e<n> of GlycoBERT, SD<seed>/epoch_<n> of
GlycoBART, in any folder structure) into training/glycotrans_models/, and run from the repository root:

    python training/evaluate_GlycoTrans_models.py                # the last saved epoch of every seed
    python training/evaluate_GlycoTrans_models.py --epoch all    # every saved epoch, one setting each

Use --dry-run to preview the sweep, or --force to refresh every score after an inference change. Run it with the Python you run
evaluate_models.py with, with transformers installed (the version the models were trained with): the tests run in this Python,
so CandyCrunch's models and these are scored with the same packages.

Each model goes through evaluate_models.py's sweep: tests/test_CandyCrunch.py's accuracy test with the checkpoint plugin and
training/glycotrans_adapter.py, which runs the model inside wrap_inference as a callable structure predictor, so it is scored on
the same test runs, with the same candidate compositions and post-processing, as CandyCrunch's checkpoints. A model stands in the
sweep as a small .pt written into its folder and named like CandyCrunch's checkpoints (GlycoBERT_E50_B64_GShS_avg_SD42_full20261109.pt,
avg or fixed as the training spectra were resampled; its fingerprint follows the model weights). Scores go to <output-dir>/<setting>.csv
(one row per test set, format and seed, e.g. GlycoBERT_E50_B64_GShS_avg_full20261109.csv) next to the CandyCrunch models' CSVs, evaluated seeds are recorded in
evaluated_checkpoints.json and skipped next time, and tests/plot_model_metrics.py redraws the benchmark plot with them.

GlycoBART runs a 32-beam search per spectrum: on a GPU (CUDA when available) a model takes much longer than a CandyCrunch one.
"""

import argparse
import ast
from collections import defaultdict
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys

from filelock import FileLock

TRAINING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAINING_DIR))
import evaluate_models  # noqa: E402
from evaluate_models import REPO_DIR, checkpoint_identity  # noqa: E402
import glycotrans_adapter as adapter  # noqa: E402

# Run in the Python that will run the tests: imports each module named on the command line, then prints the distinct import errors
# and the versions that score the models, as one JSON line
IMPORT_CHECK = """import importlib, importlib.metadata, json, sys
errors = {}
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except Exception as error:
        errors.setdefault(f"{type(error).__name__}: {error}", name)
versions = {}
for package in ("glycowork", "torch", "transformers"):
    try:
        versions[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        pass
print(json.dumps({"errors": list(errors), "versions": versions}))
"""


def check_test_environment():
    """(import errors, package versions) of this Python for CandyCrunch's accuracy test with the adapter.

    evaluate_models runs the test in this Python (sys.executable), and one without CandyCrunch's packages fails every model the
    same way, so the modules the test files and the adapter import are imported once, before any model is tested."""
    # The adapter's imports, and networkx, which CandyCrunch's structure matching imports when it runs
    modules = {"pytest", "torch", "transformers", "candycrunch.checkpoint", "candycrunch.checkpoint_plugin", "candycrunch.prediction",
               "networkx"}
    for test_file in ("test_CandyCrunch.py", "conftest.py"):
        for node in ast.parse((REPO_DIR / "tests" / test_file).read_text(encoding = "utf-8")).body:
            if isinstance(node, ast.Import):
                modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and not node.level:
                modules.add(node.module)
    check = subprocess.run([sys.executable, "-c", IMPORT_CHECK, *sorted(modules)], cwd = REPO_DIR, capture_output = True,
                           text = True)
    try:
        result = json.loads(check.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):  # the interpreter itself failed
        return [(check.stderr.strip().splitlines() or [f"exit code {check.returncode}"])[-1]], {}
    return result["errors"], result["versions"]


def model_files(models_dir: Path):
    """The glycotrans_model.json files under models_dir (following symlinked folders), and the folders that could not be read"""
    found, unreadable = [], []
    for root, _, files in os.walk(models_dir, onerror = lambda error: unreadable.append(f"{error.filename} ({error.strerror})"),
                                  followlinks = True):
        if adapter.MODEL_FILE in files:
            found.append(Path(root) / adapter.MODEL_FILE)
    return sorted(found), unreadable


def find_models(models_dir: Path, epoch: str):
    """(setting, seed, checkpoint file) of the selected epoch of every seed's training run under models_dir"""
    runs = defaultdict(list)
    info_paths, unreadable = model_files(models_dir)
    for folder in unreadable:
        print(f"Cannot read {folder}: fix its permissions (e.g. chmod -R u+rwX, or chown it to this user)", file = sys.stderr, flush = True)
    for info_path in info_paths:
        try:
            info = adapter.read_info(info_path.parent)
        except ValueError as error:
            print(f"Skip {info_path.parent}: {error}", file = sys.stderr, flush = True)
            continue
        runs[info["model"], info["batch_size"], info["split"], info.get("resample", "fixed"), info["dataset"], info["seed"]].append(
            (int(info["epoch"]), info_path.parent, info))
    if not runs:
        raise ValueError(f"No GlycoBERT or GlycoBART model folders ({adapter.MODEL_FILE}) in {models_dir}"
                         + (f"; {len(unreadable)} folder(s) there could not be read" if unreadable else ""))
    selected = []
    for run, saved in sorted(runs.items()):
        saved.sort(key = lambda s: s[0])
        picks = saved[-1:] if epoch == "last" else saved if epoch == "all" else [s for s in saved if s[0] == int(epoch)]
        if not picks:
            print(f"No epoch {epoch} of {run[0]} seed {run[-1]} (saved: {', '.join(str(s[0]) for s in saved)})", flush = True)
        selected += picks
    folders = defaultdict(list)
    for _, folder, info in selected:
        folders[adapter.checkpoint_name(info)].append(folder)
    if repeated := {name: paths for name, paths in folders.items() if len(paths) > 1}:
        raise ValueError("Several folders hold the same model setting, seed and epoch:\n" + "\n".join(
            f"{name}: {', '.join(map(str, paths))}" for name, paths in repeated.items()))
    checkpoints = []
    for _, folder, info in selected:
        path = adapter.write_checkpoint_file(folder, info)
        checkpoints.append((*checkpoint_identity(path), path))
    return sorted(checkpoints)


def main() -> int:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", type = Path, default = REPO_DIR / "training" / "glycotrans_models",
                        help = "Folder holding the trained model folders (searched recursively).")
    parser.add_argument("--output-dir", type = Path, default = REPO_DIR / "tests",
                        help = "Folder for the accuracy CSVs, evaluation history, leaderboard, and plot (shared with evaluate_models.py).")
    parser.add_argument("--epoch", default = "last", help = "Epoch to evaluate of each seed: last (default), all, or a number.")
    parser.add_argument("--dry-run", action = "store_true", help = "Show which models would run or be skipped.")
    parser.add_argument("--force", action = "store_true", help = "Re-evaluate every model, including recorded seeds.")
    parser.add_argument("--batch-size", type = int, default = None, help = "GlycoBERT inputs per batch (default 256).")
    parser.add_argument("--generation-batch-size", type = int, default = None,
                        help = "GlycoBART spectra per beam search (default 4; lower it if the GPU runs out of memory).")
    args = parser.parse_args()
    if args.epoch not in ("last", "all") and not args.epoch.isdigit():
        parser.error("--epoch takes last, all, or an epoch number")
    models_dir, output_dir = args.models_dir.expanduser().resolve(), args.output_dir.expanduser().resolve()
    if not args.dry_run:
        errors, versions = check_test_environment()
        if errors:
            parser.error(f"{sys.executable} cannot run CandyCrunch's accuracy test ({'; '.join(errors)}). Run this script with the "
                         "Python environment you run evaluate_models.py with, after installing transformers there (the version the "
                         "models were trained with)")
        print(f"Testing in {sys.executable} ({', '.join(f'{name} {version}' for name, version in versions.items())})", flush = True)
    try:
        if not models_dir.is_dir():
            raise ValueError(f"Model directory does not exist: {models_dir}")
        checkpoints = find_models(models_dir, args.epoch)
        # The accuracy tests (evaluate_models.run_accuracy_test) load the adapter as a pytest plugin
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(TRAINING_DIR), os.environ.get("PYTHONPATH")]))
        os.environ["PYTEST_PLUGINS"] = ",".join(filter(None, [os.environ.get("PYTEST_PLUGINS"), "glycotrans_adapter"]))
        if args.batch_size:
            os.environ["GLYCOTRANS_BATCH_SIZE"] = str(args.batch_size)
        if args.generation_batch_size:
            os.environ["GLYCOTRANS_GENERATION_BATCH_SIZE"] = str(args.generation_batch_size)
        if not args.dry_run:
            output_dir.mkdir(parents = True, exist_ok = True)
        # As evaluate_models.py: sweeps sharing an output folder wait for each other
        with nullcontext() if args.dry_run else FileLock(output_dir / ".evaluate_models.lock"):
            return evaluate_models.evaluate_checkpoints(checkpoints, output_dir, args.dry_run, args.force)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
