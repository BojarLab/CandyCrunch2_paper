"""Opt-in pytest checkpoint selection for CandyCrunch's accuracy test.

Example (run from the repository root, as tests/evaluate_candycrunch_models.py runs it: with candycrunch_training/ on PYTHONPATH, and
with pytest's plugin autoloading off, so that a broken plugin of another installed package cannot stop the test)::

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=candycrunch_training python -m pytest -o addopts= -p checkpoint_plugin \
        --checkpoint trained_models/<checkpoint>.pt --accuracy-csv scores.csv tests/test_CandyCrunch.py -k candycrunch_accuracy

--checkpoint makes the checkpoint the default model of wrap_inference (checkpoint_context.use_checkpoint); pytest-xdist workers each
load it (with autoloading off, -n needs -p xdist). Tests specifically comparing the shipped PyTorch and ONNX models should run without it.
--accuracy-csv writes the run's scores: one row per test set and input format, with F1, precision, recall and the error counts
(NotPicked, Wrong, FP) averaged over the set's files. tests/evaluate_candycrunch_models.py collects these rows per seed in Results/.
Batch and quantification scores are left out.
"""

import csv
from pathlib import Path
from statistics import fmean

import pytest


def pytest_addoption(parser):
    group = parser.getgroup("candycrunch checkpoint")
    group.addoption("--checkpoint", help="Training checkpoint to use as the inference default")
    group.addoption("--checkpoint-device", default=None, help="PyTorch device (default: CUDA when available, otherwise CPU)")
    group.addoption("--checkpoint-temperature", type=float, default=1.15, help="Inference calibration temperature (default: 1.15)")
    group.addoption("--accuracy-csv", default=None, help="Write the checkpoint's accuracy scores to this CSV file")


def pytest_configure(config):
    model_path = config.getoption("--checkpoint")
    if not model_path:
        return
    if getattr(getattr(config, "option", None), "numprocesses", 0) and not hasattr(config, "workerinput"):
        return
    from contextlib import ExitStack
    from checkpoint_context import use_checkpoint

    cleanup = ExitStack()
    config.add_cleanup(cleanup.close)
    try:
        cleanup.enter_context(use_checkpoint(
            model_path,
            device=config.getoption("--checkpoint-device"),
            temperature=config.getoption("--checkpoint-temperature"),
        ))
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        raise pytest.UsageError(f"Cannot select checkpoint {model_path!r}: {error}") from error


def pytest_report_header(config):
    model_path = config.getoption("--checkpoint")
    if model_path:
        return f"CandyCrunch checkpoint: {model_path}"


METRICS = {"F1": 0, "Prec": 1, "Rec": 2, "NotPicked": 3, "Wrong": 4, "FP": 6}


def _accuracy_rows(collector):
    """The accuracy test's scores per test set and input format (the conftest collector's full scores, averaged over the set's files)"""
    if not collector.param_names:
        return []
    # The collector's parameters after test_dict: supplement, experimental, format
    names = list(collector.param_names)[1:]
    rows = []
    for dataset, parameter_results in sorted(collector.dict_full_results.items()):
        if dataset.endswith("_batch"):
            continue
        for params, scores in sorted(parameter_results.items()):
            parameters = dict(zip(names, params))
            if not scores or parameters.get("format") == "quant":
                continue
            rows.append({
                "test_dict": dataset,
                **{name: parameters[name] for name in ("supplement", "experimental", "format")},
                **{name: fmean(score[index] for score in scores) for name, index in METRICS.items()},
            })
    return rows


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_sessionfinish(session, exitstatus):
    yield
    config = session.config
    if hasattr(config, "workerinput") or getattr(config.option, "collectonly", False):
        return
    csv_output = config.getoption("--accuracy-csv")
    collector = getattr(config, "collector", None)
    if not config.getoption("--checkpoint") or not csv_output or collector is None:
        return
    rows = _accuracy_rows(collector)
    if not rows:
        return
    path = Path(config.invocation_params.dir) / Path(csv_output).expanduser()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
