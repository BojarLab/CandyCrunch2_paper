"""Evaluate new or changed training checkpoints and update the benchmark plot.

Run python tests/evaluate_candycrunch_models.py (the paths are relative to the repository, so from any folder): it scores the
checkpoints in trained_models/ with CandyCrunch's accuracy test (tests/test_CandyCrunch.py, with the checkpoint plugin of
candycrunch_training/) and writes the scores and the plot to Results/. Use --dry-run to preview the sweep, or --force to
refresh every score after an inference change.
"""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock
import pandas as pd


REPO_DIR = Path(__file__).resolve().parents[1]
# The checkpoint plugin (checkpoint_plugin.py) and checkpoint_context.py: in this repository, not in CandyCrunch's package
TRAINING_DIR = REPO_DIR / "candycrunch_training"
MODELS_DIR = REPO_DIR / "trained_models"
RESULTS_DIR = REPO_DIR / "Results"
# CandyCrunch's accuracy test, which every model is scored with
TEST_FILES = ("tests/test_CandyCrunch.py", "tests/conftest.py")
METRIC_COLUMNS = {"test_dict", "format", "F1", "Prec", "Rec"}


def missing_test_files() -> list[str]:
    """The files of CandyCrunch's accuracy test that are not in tests/ (CandyCrunch's PyPI package does not ship its tests)."""
    return [name for name in TEST_FILES if not (REPO_DIR / name).is_file()]


def test_environment() -> dict:
    """os.environ with candycrunch_training/ on PYTHONPATH, so that pytest finds -p checkpoint_plugin (and its checkpoint_context), and with
    pytest's plugin autoloading off: the test needs no other plugin, and a broken one would stop it before it starts (e.g. "No module named
    'platformdirs.pytest_plugin'" when an older platformdirs in ~/.local shadows the environment's)."""
    return {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTHONPATH": os.pathsep.join(filter(None, [str(TRAINING_DIR), os.environ.get("PYTHONPATH")]))}


def checkpoint_identity(checkpoint: Path) -> tuple[str, int]:
    """Recover the benchmark setting and seed from a training checkpoint name."""
    name = checkpoint.stem.removeprefix("CandyCrunch_")
    match = re.fullmatch(r"(.+)_SD(-?\d+)_(.+)", name)
    if match is None:
        raise ValueError(f"Expected a checkpoint name containing _SD<seed>_: {checkpoint.name}")
    model_setting, seed, dataset = match.groups()
    return f"{model_setting}_{dataset}", int(seed)


def read_scores(path: Path, *, seeded: bool) -> pd.DataFrame:
    required = METRIC_COLUMNS | ({"seed"} if seeded else set())
    scores = pd.read_csv(path, keep_default_na=False)
    if not required.issubset(scores.columns):
        raise ValueError(f"Missing accuracy columns in {path}: {sorted(required.difference(scores.columns))}")
    for metric in ("F1", "Prec", "Rec"):
        scores[metric] = pd.to_numeric(scores[metric], errors="raise")
        if not scores[metric].between(0, 1).all():
            raise ValueError(f"Invalid {metric} values in {path}")
    if seeded:
        scores["seed"] = pd.to_numeric(scores["seed"], errors="raise")
    return scores


def run_accuracy_test(checkpoint: Path, seed_csv: Path) -> int:
    return subprocess.run(
        [
            sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "--input-format", "both",
            "-p", "checkpoint_plugin", "--checkpoint", str(checkpoint), "--accuracy-csv", str(seed_csv),
            "tests/test_CandyCrunch.py", "-k", "candycrunch_accuracy", "-rs",
        ],
        cwd=REPO_DIR, check=False, env=test_environment(),
    ).returncode


def save_history(history: dict, path: Path, temp_dir: Path) -> None:
    temporary = temp_dir / path.name
    temporary.write_text(json.dumps(history, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def evaluate_checkpoints(checkpoints, output_dir: Path, dry_run: bool, force: bool) -> int:
    history_path = output_dir / "evaluated_checkpoints.json"
    first_run = not history_path.exists()
    history = {} if first_run else json.loads(history_path.read_text(encoding="utf-8"))
    if not isinstance(history, dict):
        raise ValueError(f"Expected a JSON object in {history_path}")

    existing = {}
    pending = []
    for setting, seed, path in checkpoints:
        csv_path = output_dir / f"{setting}.csv"
        if setting not in existing:
            existing[setting] = read_scores(csv_path, seeded=True) if csv_path.is_file() and csv_path.stat().st_size else pd.DataFrame()
        scores = existing[setting]
        rows = 0 if scores.empty else int((scores["seed"] == seed).sum())
        stat = path.stat()
        fingerprint = {"name": path.name, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        records = history.setdefault(setting, {})
        key = str(seed)
        # Older CSVs predate the journal. Adopt their scored seeds only if the
        # results file is at least as recent as the checkpoint.
        if first_run and not force and rows and csv_path.stat().st_mtime_ns >= stat.st_mtime_ns:
            records[key] = {"file": fingerprint, "rows": rows, "pytest_exit_code": None}
        record = records.get(key, {})
        if not force and rows and record.get("file") == fingerprint and record.get("rows") == rows:
            print(f"Skip {path.name} (scores present)", flush=True)
            continue
        records.pop(key, None)
        pending.append((setting, seed, path, fingerprint))
        if dry_run:
            print(f"Test {path.name} -> {csv_path}")

    print(f"{len(checkpoints)} checkpoints: {len(pending)} to test, {len(checkpoints) - len(pending)} skipped.", flush=True)
    if dry_run:
        return 0
    if pending and (missing := missing_test_files()):
        raise ValueError(f"Cannot score models: {', '.join(missing)} not found in {REPO_DIR} (CandyCrunch's accuracy test, which "
                         "CandyCrunch's PyPI package does not include)")

    failed = []
    with TemporaryDirectory(prefix="evaluate_models_", dir=output_dir) as temp_path:
        temp_dir = Path(temp_path)
        if pending or first_run:
            # Invalidate pending records now, so an interrupted --force is resumable.
            save_history(history, history_path, temp_dir)
        for setting, seed, path, fingerprint in pending:
            print(f"\n=== Testing {path.name} (seed {seed}) ===", flush=True)
            seed_csv = temp_dir / "seed.csv"
            seed_csv.unlink(missing_ok=True)
            code = run_accuracy_test(path, seed_csv)
            if code not in (0, 1) or not seed_csv.is_file():
                print(f"No completed accuracy export for {path.name} (pytest exit {code}).", file=sys.stderr)
                failed.append(path.name)
                continue
            try:
                scores = read_scores(seed_csv, seeded=False)
                if scores.empty:
                    raise ValueError("The checkpoint produced zero scores.")
            except (OSError, ValueError) as error:
                print(f"Could not read results for {path.name}: {error}", file=sys.stderr)
                failed.append(path.name)
                continue

            prior = existing[setting]
            other_seeds = prior.loc[prior["seed"] != seed] if not prior.empty else prior
            updated = pd.concat([other_seeds, scores.assign(seed=seed)], ignore_index=True)
            updated = updated.sort_values("seed", kind="stable")
            csv_path = output_dir / f"{setting}.csv"
            staged = temp_dir / "combined.csv"
            updated.to_csv(staged, index=False)
            staged.replace(csv_path)
            existing[setting] = updated
            history[setting][str(seed)] = {"file": fingerprint, "rows": len(scores), "pytest_exit_code": code}
            save_history(history, history_path, temp_dir)
            print(f"Saved seed {seed} to {csv_path}", flush=True)
            if code:
                failed.append(path.name)

    if failed:
        print("Failed checkpoints:\n" + "\n".join(failed), file=sys.stderr)
    if any(not scores.empty for scores in existing.values()):
        result = subprocess.run(
            [sys.executable, str(RESULTS_DIR / "plot_model_metrics.py"), "--results-dir", str(output_dir)],
            cwd=REPO_DIR, check=False,
        )
        if result.returncode:
            return result.returncode
    return int(bool(failed))


def evaluate_models(models_dir: Path, output_dir: Path, dry_run: bool = False, force: bool = False) -> int:
    models_dir, output_dir = models_dir.resolve(), output_dir.resolve()
    if not models_dir.is_dir():
        raise ValueError(f"Model directory does not exist: {models_dir}")
    checkpoints = sorted((*checkpoint_identity(p), p) for p in models_dir.glob("*.pt") if p.is_file())
    if not checkpoints:
        raise ValueError(f"No .pt checkpoints found in {models_dir}")
    if len({(setting, seed) for setting, seed, _ in checkpoints}) != len(checkpoints):
        raise ValueError("Multiple checkpoints have the same setting and seed.")

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
    # Concurrent sweeps sharing an output folder must read the journal after
    # the previous writer has finished updating the CSVs.
    with nullcontext() if dry_run else FileLock(output_dir / ".evaluate_models.lock"):
        return evaluate_checkpoints(checkpoints, output_dir, dry_run, force)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR,
                        help="Folder holding the CandyCrunch_*.pt checkpoints (default: trained_models).")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR,
                        help="Folder for the accuracy CSVs, evaluation history and plot (default: Results).")
    parser.add_argument("--dry-run", action="store_true", help="Show which checkpoints would run or be skipped.")
    parser.add_argument("--force", action="store_true", help="Re-evaluate every checkpoint, including recorded seeds.")
    args = parser.parse_args()
    try:
        return evaluate_models(args.models_dir.expanduser(), args.output_dir.expanduser(), args.dry_run, args.force)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
