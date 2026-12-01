"""Plot seed-averaged error counts (NotPicked, Wrong, FP) from the model result CSVs and test each model against the first one.

NotPicked: ground-truth peaks with no prediction matched to them (these lower recall). Wrong: matched peaks whose
predicted structure is not exactly the annotated one (partial credit by structural similarity, so they lower recall by
1 - similarity). FP: predictions matched to no ground-truth peak (these lower precision). Counts are per test file (a test
set with several files is averaged over them), then averaged over the benchmark cases within each seed. Lower is better.
"""

from plot_model_metrics import Figure, main


ERRORS = Figure(
    columns={"NotPicked": "Not picked", "Wrong": "Wrong structure", "FP": "False positive"},
    # Not the metric colours, so that one colour never stands for two quantities across the two figures
    colors=("#2A78D6", "#E0457B", "#B08900"),
    title="CandyCrunch annotation errors",
    xlabel="Mean count per test file (lower is better)",
    output="model_errors.png",
    decimals=2,
    xmax=None,
    lower_is_better=True,
)


if __name__ == "__main__":
    main(ERRORS, __doc__)
