"""Plot seed-averaged benchmark metrics from the model result CSVs and test each model against the first one."""

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from textwrap import fill

import pandas as pd
import viscose as vc
from scipy import stats


# Results/: the model CSVs that tests/evaluate_models.py writes, and the plots
RESULTS_DIR = Path(__file__).resolve().parent
CNN2_SETTING = "GShS_HD1024_N(layer)_ACT(leaky_relu)_EACT(leaky_relu)_RU6D(Pw)CH64SE(F)_CELOSS_NoCS"
# Display names. Pr: contrastive pretraining of the encoder (UnsupConPtE10T0.1), written after the model's name (CNN2.Pr,
# CNN2.MoC10K4Pr). CNN2.MoC10K4sPr trained on the current data is the model of CandyCrunch2. Models are listed in this order
MODEL_LABELS = {
    "CNN_ShCl_GShS_CMLOSS_NoCS_avg_full20261109": "CNN(2024)",
    "CNN_ShCl_GShS_CMLOSS_NoCS_UnsupConPtE10T0.1_avg_full20261109": "CNN(2024).Pr",
    f"CNN2_ShCl_{CNN2_SETTING}_avg_full20261109": "CNN2",
    f"CNN2_ShCl_{CNN2_SETTING}_UnsupConPtE10T0.1_avg_full20261109": "CNN2.Pr",
    # f"CNN2_MoC10K1W0.1_{CNN2_SETTING}_avg_full20261109": "CNN2.MoC10K1",
    f"CNN2_MoC10K4W0.1_{CNN2_SETTING}_avg_full20261109": "CNN2.MoC10K4",
    f"CNN2_MoC10K4W0.1_{CNN2_SETTING}_UnsupConPtE10T0.1_avg_full20261109": "CNN2.MoC10K4Pr",
    f"CNN2_MoC10K4W0.1S_{CNN2_SETTING}_avg_full20261109": "CNN2.MoC10K4s",
    f"CNN2_MoC10K4W0.1S_{CNN2_SETTING}_UnsupConPtE10T0.1_avg_full20261109": "CNN2.MoC10K4sPr",
    "GlycoBERT_E50_B128_GShS_avg_full20261109": "GlycoBERT",
    "GlycoBART_E30_B64_GShS_avg_full20261109": "GlycoBART"}
METRICS = {"F1": "F1", "Prec": "Precision", "Rec": "Recall"}
# A benchmark case is one test set in one input format (GPST000153_N and _O are scored from both mzML and xlsx)
CASE = ["test_dict", "format"]


@dataclass(frozen=True)
class Figure:
    """Three CSV columns (with their legend labels) and how to plot and report them."""
    columns: dict[str, str]
    colors: tuple[str, ...]
    title: str
    xlabel: str
    output: str  # default file name in the results directory
    decimals: int = 4
    xmax: float | None = 1.0  # None fits the axis to the data
    lower_is_better: bool = False


SCORES = Figure(METRICS, ("#514096", "#127362", "#A34E20"), "CandyCrunch model benchmark", "Mean score", "model_metrics.png")


def discover_results(directory: Path, columns: dict[str, str] = METRICS) -> list[Path]:
    """Find top-level evaluator CSVs by their columns, including new model settings."""
    required = {"test_dict", "format", "seed", *columns}
    paths = []
    for path in directory.glob("*.csv"):
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as handle:
            try:
                columns = next(csv.reader(handle), [])
            except (UnicodeDecodeError, csv.Error):
                continue
        if required.issubset(columns):
            paths.append(path)
    # In MODEL_LABELS' order (CNN(2024) first, the baseline of the tests), then any other setting by its file name
    order = {stem: index for index, stem in enumerate(MODEL_LABELS)}
    return sorted(paths, key=lambda p: (order.get(p.stem, len(order)), p.stem))


def read_scores(path: Path, columns: dict[str, str] = METRICS) -> pd.DataFrame:
    """Read one row per benchmark case and seed."""
    scores = pd.read_csv(path, usecols=[*CASE, "seed", *columns])
    if scores.empty or scores.isna().any().any():
        raise ValueError(f"Expected populated {', '.join([*CASE, 'seed', *columns])} columns.")
    return scores


def seed_metrics(scores: pd.DataFrame, columns: dict[str, str] = METRICS) -> pd.DataFrame:
    """Average the benchmark cases within each seed."""
    return scores.groupby("seed")[list(columns)].mean()


def warn_missing_cases(model_names: list[str], results: list[pd.DataFrame]) -> None:
    """Name the benchmark cases a seed has no scores for, out of all the models' cases: its mean is over fewer cases, so not comparable."""
    every_case = set().union(*(set(zip(scores["test_dict"], scores["format"])) for scores in results))
    for name, scores in zip(model_names, results):
        missing = {}
        for seed, seed_scores in scores.groupby("seed"):
            for case in sorted(every_case - set(zip(seed_scores["test_dict"], seed_scores["format"]))):
                missing.setdefault(case, []).append(str(seed))
        if missing:
            cases = "; ".join(f"{test_dict} {fmt} (seeds {', '.join(seeds)})" for (test_dict, fmt), seeds in missing.items())
            print(f"Warning: {name} has no scores for {cases}. Its means are over fewer benchmark cases than the other models'.\n")


def compare(
    baseline: pd.DataFrame, model: pd.DataFrame, columns: dict[str, str] = METRICS, lower_is_better: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Test a model against the baseline on each metric, over training seeds and over test sets.

    Seeds, Welch: unpaired t-test on the seed means.
    Seeds, paired: t-test on the per-seed differences, matching runs by seed number. The train/validation split is the
    same file for every seed, so a seed only sets weight initialization and batch order, which two models do not share:
    the pairing is by label, and matching the seeds differently would change its P. Read it next to the Welch test.
    Test sets, Wilcoxon: signed-rank test on the per-set differences of the seed-averaged scores. Both models are scored
    on the same test sets, so these are paired; a set scored from two input formats counts once (formats averaged).
    A set is better where the score rose, or fell if lower_is_better (error counts).
    Returns the table (one row per metric) and the sample sizes.
    """
    shared = baseline[CASE].drop_duplicates().merge(model[CASE].drop_duplicates())
    left_out = len(baseline[CASE].drop_duplicates()) + len(model[CASE].drop_duplicates()) - 2 * len(shared)
    if left_out:
        print(f"  {left_out} benchmark cases scored for only one of the two models are left out of these tests")
    baseline, model = baseline.merge(shared), model.merge(shared)
    seeds = [seed_metrics(scores, columns) for scores in (baseline, model)]
    pairs = seeds[0].index.intersection(seeds[1].index)
    if len(pairs) < max(len(seeds[0]), len(seeds[1])):
        print(f"  The paired test uses only the seeds both models were trained with ({len(pairs)} of "
              f"{max(len(seeds[0]), len(seeds[1]))})")
    sets = [scores.groupby("test_dict")[list(columns)].mean() for scores in (baseline, model)]
    rows = {}
    for metric in columns:
        row = dict.fromkeys(
            ("welch_low", "welch_high", "welch_p", "paired_low", "paired_high", "paired_p", "wilcoxon_p"), float("nan"))
        row["change"] = seeds[1][metric].mean() - seeds[0][metric].mean()
        if min(len(seeds[0]), len(seeds[1])) > 1:
            welch = stats.ttest_ind(seeds[1][metric], seeds[0][metric], equal_var=False)
            interval = welch.confidence_interval(0.95)
            row.update(welch_low=interval.low, welch_high=interval.high, welch_p=welch.pvalue)
        if len(pairs) > 1:
            paired = stats.ttest_rel(seeds[1].loc[pairs, metric], seeds[0].loc[pairs, metric])
            interval = paired.confidence_interval(0.95)
            row.update(paired_low=interval.low, paired_high=interval.high, paired_p=paired.pvalue)
        differences = sets[1][metric] - sets[0][metric]
        higher, lower = int((differences > 0).sum()), int((differences < 0).sum())
        row.update(better=lower if lower_is_better else higher, worse=higher if lower_is_better else lower)
        if row["better"] + row["worse"]:
            row["wilcoxon_p"] = stats.wilcoxon(differences).pvalue
        rows[metric] = row
    sizes = {"baseline_seeds": len(seeds[0]), "model_seeds": len(seeds[1]), "seed_pairs": len(pairs), "test_sets": len(sets[0])}
    return pd.DataFrame(rows).T, sizes


def format_score(mean: float, sd: float, decimals: int = 4) -> str:
    return f"{mean:.{decimals}f} ± {sd:.{decimals}f}" if pd.notna(sd) else f"{mean:.{decimals}f} (SD n/a)"


def format_p(p: float) -> str:
    if pd.isna(p):
        return "n/a"
    return f"{p:.1e}" if p < 0.001 else f"{p:.2g}"


def format_ci(lows: pd.Series, highs: pd.Series, decimals: int = 4) -> pd.Series:
    intervals = [f"[{low:+.{decimals}f}, {high:+.{decimals}f}]" if pd.notna(low) else "n/a" for low, high in zip(lows, highs)]
    return pd.Series(intervals, index=lows.index)


def nice_step(span: float) -> float:
    """Tick step of 1, 2 or 5 times a power of ten that splits span into at most five intervals."""
    power = 10 ** math.floor(math.log10(span / 5))
    return next(m * power for m in (1, 2, 5, 10) if m * power >= span / 5)


def plot(
    means: pd.DataFrame, deviations: pd.DataFrame, pvalues: pd.DataFrame, test: str, seed_counts: list[int], output: Path | None,
    figure: Figure = SCORES,
) -> vc.Figure:
    """Draw the bars, save them to output unless it is None, and return the figure (which a notebook shows)."""
    model_labels = [
        fill(f"{name.replace('_', ' ')} ({count} {'seed' if count == 1 else 'seeds'})", width=52)
        for name, count in zip(means.index, seed_counts)
    ]
    label_lines = max(label.count("\n") + 1 for label in model_labels)
    row_height = max(0.7, 0.20 * label_lines)
    fig, ax = vc.subplots(figsize=(11, 2.5 + row_height * len(means)), palette="aura")
    subtitle = "Dots mark ±1 sample SD across training seeds"
    if pvalues.notna().to_numpy().any():
        # Capital P (Nature style); this font's lowercase p looks like rho
        subtitle += (f"; P: Welch's t-test against {means.index[0]} on the seed means" if test == "welch"
                     else f"; P: paired t-test against {means.index[0]}, runs matched by seed")
    fig.suptitle(figure.title, subtitle)
    # Fitted to the data, the axis puts the end of the longest bar's SD at about 78% of its width, leaving room for labels
    span = figure.xmax or (means + deviations.fillna(0)).to_numpy().max() / 0.78
    step = nice_step(span)
    xmax = math.ceil(round(span / step, 9)) * step
    centers = list(reversed(range(len(means))))
    for (metric, label), offset, color in zip(figure.columns.items(), (0.24, 0.0, -0.24), figure.colors):
        positions = [center + offset for center in centers]
        values = means[metric].tolist()
        ax.barh(positions, values, height=0.2, color=color, label=label)
        for position, value, sd, p in zip(positions, values, deviations[metric], pvalues[metric]):
            left = right = value
            if pd.notna(sd):
                left, right = value - sd, value + sd
                ax.hlines(position, left, right, color="ink", lw=0.9, z=5)
                ax.scatter(
                    [left, right], [position, position], s=11, color="ink",
                    edge=("#FFFFFF", 0.6), density=False, z=6,
                )
            text = f"{value:.{figure.decimals}f}" + ("" if pd.isna(p) else f"   P = {format_p(p)}")
            # A label with a P value needs more room to the right of the bar
            inside_bar = right > (0.93 if pd.isna(p) else 0.85) * xmax
            ax.text(
                left - 0.012 * xmax if inside_bar else right + 0.012 * xmax,
                position,
                text,
                ha="right" if inside_bar else "left",
                color="#FFFFFF" if inside_bar else "ink",
                size=8.5,
            )

    ax.set_yticks(centers, model_labels)
    ax.set_ylim(-0.5, len(means) - 0.5)
    ax.set_xlim(0, xmax)
    ticks = [round(i * step, 10) for i in range(round(xmax / step) + 1)]
    ax.set_xticks(ticks, fmt=f"{{:.{max(0, -math.floor(math.log10(step)))}f}}")
    ax.set_xlabel(figure.xlabel)
    ax.grid()
    ax.legend("below")
    if output is not None:
        fig.save(output, dpi=200)
    return fig


def main(figure: Figure = SCORES, description: str = __doc__) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "csv", type=Path, nargs="*",
        help="Plot only these result files, in the given order; the first is the baseline the others are tested against.",
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="Folder to scan for model CSVs (default: Results).")
    parser.add_argument(
        "-o", "--output", type=Path,
        help=f"Plot path (default: {figure.output} in the results directory). Supports .png, .svg, and .pdf.",
    )
    parser.add_argument(
        "--plot-test", choices=("welch", "paired"), default="welch",
        help="Seed-level test whose P is shown next to the bars (default: welch). Both tests are printed.",
    )
    args = parser.parse_args()
    try:
        paths = args.csv or discover_results(args.results_dir, figure.columns)
    except OSError as error:
        parser.error(str(error))
    if not paths:
        parser.error(f"No benchmark CSVs found in {args.results_dir}. Expected {', '.join([*CASE, 'seed', *figure.columns])}.")
    model_names = [MODEL_LABELS.get(path.stem, path.stem) for path in paths]
    results = []
    for path in paths:
        try:
            results.append(read_scores(path, figure.columns))
        except (OSError, TypeError, ValueError) as error:
            parser.error(f"{path}: {error}")
    warn_missing_cases(model_names, results)
    per_seed = [seed_metrics(scores, figure.columns) for scores in results]
    seed_counts = [len(seeds) for seeds in per_seed]

    means = pd.DataFrame([seeds.mean() for seeds in per_seed], index=model_names)
    spreads = pd.DataFrame([seeds.std(ddof=1) for seeds in per_seed], index=model_names)
    summary = pd.DataFrame({"Seeds": seed_counts}, index=model_names)
    for metric, label in figure.columns.items():
        summary[label] = [format_score(mean, sd, figure.decimals) for mean, sd in zip(means[metric], spreads[metric])]
    print("Mean ± sample SD across training seeds")
    print(summary.to_string())

    plot_pvalues = [pd.Series(float("nan"), index=list(figure.columns))]
    if len(results) > 1:
        print(f"\nTests against {model_names[0]}")
        print("  Seeds, Welch: unpaired t-test on the seed means")
        print("  Seeds, paired: t-test on the per-seed differences, matching runs by seed number "
              "(the seed sets only weight initialization and batch order)")
        print("  Test sets, Wilcoxon: signed-rank test on each test set's seed-averaged score")
    for name, scores in zip(model_names[1:], results[1:]):
        print(f"\n{name}")
        table, sizes = compare(results[0], scores, figure.columns, figure.lower_is_better)
        plot_pvalues.append(table[f"{args.plot_test}_p"])
        welch = f"Seeds, Welch ({sizes['model_seeds']} vs {sizes['baseline_seeds']})"
        paired = f"Seeds, paired ({sizes['seed_pairs']} {'pair' if sizes['seed_pairs'] == 1 else 'pairs'})"
        wilcoxon = f"Test sets, Wilcoxon ({sizes['test_sets']})"
        report = pd.DataFrame({
            ("", "Change"): table["change"].map(f"{{:+.{figure.decimals}f}}".format),
            (welch, "95% CI"): format_ci(table["welch_low"], table["welch_high"], figure.decimals),
            (welch, "P"): table["welch_p"].map(format_p),
            (paired, "95% CI"): format_ci(table["paired_low"], table["paired_high"], figure.decimals),
            (paired, "P"): table["paired_p"].map(format_p),
            (wilcoxon, "better/worse"): table["better"].astype(int).astype(str) + "/" + table["worse"].astype(int).astype(str),
            (wilcoxon, "P"): table["wilcoxon_p"].map(format_p),
        }).rename(index=figure.columns)
        print(report.to_string())

    output = args.output or args.results_dir / figure.output
    plot(means, spreads, pd.DataFrame(plot_pvalues, index=model_names), args.plot_test, seed_counts, output, figure)
    print(f"\nSaved plot to {output.resolve()}")


if __name__ == "__main__":
    main()
