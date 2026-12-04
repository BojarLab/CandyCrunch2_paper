"""Opt-in pytest checkpoint selection for CandyCrunch's accuracy test.

Example (run from the repository root, as tests/evaluate_candycrunch_models.py runs it: with candycrunch_training/ on PYTHONPATH, and
with pytest's plugin autoloading off, so that a broken plugin of another installed package cannot stop the test)::

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=candycrunch_training python -m pytest -o addopts= -p checkpoint_plugin \
        --checkpoint trained_models/<checkpoint>.pt --accuracy-csv scores.csv tests/test_CandyCrunch.py -k candycrunch_accuracy

--checkpoint makes the checkpoint the default model of wrap_inference (checkpoint_context.use_checkpoint); pytest-xdist workers each
load it (with autoloading off, -n needs -p xdist). Tests specifically comparing the shipped PyTorch and ONNX models should run without it.
--accuracy-csv writes the run's scores: one row per test set and input format, with F1, precision, recall and the error counts
(NotPicked, Wrong, FP) averaged over the set's files. tests/evaluate_candycrunch_models.py collects these rows per seed in Results/.
Batch and quantification scores are left out, and so is a test set whose test stopped with an error (it scored part of its files or
none); the run names those.
A checkpoint run neither checks against nor writes tests/test_results_log.json, the regression baseline of the shipped model.
"""

import csv
import sys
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
        loaded = cleanup.enter_context(use_checkpoint(
            model_path,
            device=config.getoption("--checkpoint-device"),
            temperature=config.getoption("--checkpoint-temperature"),
        ))
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        raise pytest.UsageError(f"Cannot select checkpoint {model_path!r}: {error}") from error
    # -q leaves out the report header, so the device is printed here and again with the run's scores
    config._checkpoint_device = _device_of(loaded["model"])
    print(f"Model on {config._checkpoint_device}", flush=True)


def _device_of(model):
    """Where the model runs, with the GPU's name; a CPU line says why when PyTorch sees no GPU"""
    import torch

    device = getattr(model, "device", None)  # a GlycoTrans model keeps its device
    if device is None:
        try:
            device = next(model.parameters()).device
        except (AttributeError, StopIteration, TypeError):
            return "an unknown device"
    device = torch.device(device)
    if device.type == "cuda":
        return f"{device} ({torch.cuda.get_device_name(device)})"
    if not torch.cuda.is_available():
        return f"{device}: PyTorch {torch.__version__} sees no GPU (torch.cuda.is_available() is False)"
    return f"{device} (--checkpoint-device)"


def pytest_report_header(config):
    model_path = config.getoption("--checkpoint")
    if model_path:
        return f"CandyCrunch checkpoint: {model_path}"


def pytest_sessionstart(session):
    # tests/test_results_log.json holds the scores of the last run, whichever model that was. Checked against it, a checkpoint fails every
    # test set where it is 0.04 below that model (so every run exited 1, hiding real errors); written to it, the baseline becomes this checkpoint
    config = session.config
    collector = getattr(config, "collector", None)
    if config.getoption("--checkpoint") and collector is not None:
        collector.previous_results = {}
        collector.save_current_results = lambda: None


# Accuracy tests that stopped with an error rather than at an assertion, as (test set, file group, error)
_unscored = []


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if (report.when == "call" and report.failed and getattr(item, "originalname", "") == "test_candycrunch_accuracy"
            and call.excinfo is not None and not call.excinfo.errisinstance(AssertionError)):
        # user_properties reach the controller of a pytest-xdist run too
        params = item.callspec.params
        report.user_properties.append(("unscored", (params["test_params"]["test_dict"]["name"], params["file_group"],
                                                    f"{call.excinfo.typename}: {call.excinfo.value}")))


def pytest_runtest_logreport(report):
    _unscored.extend(value for name, value in report.user_properties if name == "unscored")


METRICS = {"F1": 0, "Prec": 1, "Rec": 2, "NotPicked": 3, "Wrong": 4, "FP": 6}


def _accuracy_rows(collector, input_format, unscored=()):
    """The accuracy test's scores per test set and input format (the conftest collector's full scores, averaged over the set's files),
    without the test sets (and file groups) in unscored"""
    if not collector.param_names:
        return []
    # The collector's parameters after test_dict: supplement, experimental, format
    names = list(collector.param_names)[1:]
    skipped = {(dataset, group) for dataset, group, _ in unscored}
    rows = []
    for dataset, parameter_results in sorted(collector.dict_full_results.items()):
        if dataset.endswith("_batch"):
            continue
        for params, scores in sorted(parameter_results.items()):
            parameters = dict(zip(names, params))
            if not scores or parameters.get("format") == "quant":
                continue
            # With --input-format both, the xlsx group scores the .xlsx (and .mgf) files and the mzml group the MS1 files
            group = input_format if input_format != "both" else "xlsx" if parameters.get("format") == "xlsx" else "mzml"
            if (dataset, group) in skipped:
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
    for dataset, group, error in _unscored:
        print(f"Left out of the accuracy CSV: {dataset} ({group} files), whose test stopped with {error}", file=sys.stderr)
    rows = _accuracy_rows(collector, config.getoption("--input-format", default="both"), _unscored)
    if not rows:
        return
    path = Path(config.invocation_params.dir) / Path(csv_output).expanduser()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # The number Results/ and its plots average; the Weighted Summary above weights each test set by its number of files, per format
    print(f"\nAccuracy CSV: {len(rows)} rows (test set x input format), mean F1 {fmean(row['F1'] for row in rows):.4f}, as Results/ "
          "averages them (each row counts once; the Weighted Summary above weights test sets by their number of files). "
          f"Model on {getattr(config, '_checkpoint_device', 'an unknown device')}")
