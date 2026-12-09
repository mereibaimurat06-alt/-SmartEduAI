import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics
from sklearn.calibration import CalibrationDisplay


def score(target, prediction, threshold=.5):
    labels = prediction >= threshold
    loss = metrics.log_loss(target, prediction, labels=[0, 1])
    return dict(accuracy=metrics.accuracy_score(target, labels),
                precision=metrics.precision_score(target, labels, zero_division=0),
                recall=metrics.recall_score(target, labels, zero_division=0),
                f1=metrics.f1_score(target, labels, zero_division=0),
                roc_auc=metrics.roc_auc_score(target, prediction) if np.unique(target).size == 2 else None,
                balanced_accuracy=metrics.balanced_accuracy_score(target, labels),
                pr_auc=metrics.average_precision_score(target, prediction),
                log_loss=loss, binary_crossentropy=loss,
                brier=metrics.brier_score_loss(target, prediction))


def report(target, predictions, history, output, metadata, thresholds=None, selected="lstm"):
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    thresholds = thresholds or {}
    scores = {name: score(target, values, thresholds.get(name, .5)) for name, values in predictions.items()}
    (output / "metrics.json").write_text(json.dumps(dict(
        subject=metadata["subject"], dataset=metadata["dataset"], test_predictions=len(target),
        selected_model=selected, thresholds=thresholds, models=scores), indent=2), encoding="utf-8")
    with (output / "model_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", *next(iter(scores.values()))])
        writer.writeheader()
        writer.writerows(dict(model=name, **result) for name, result in scores.items())

    def save(fig, name):
        fig.savefig(figures / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    for metric in ("loss", "accuracy"):
        fig, ax = plt.subplots()
        ax.plot(history[metric], label="Train")
        ax.plot(history[f"val_{metric}"], label="Validation")
        ax.set(xlabel="Epoch", ylabel=metric.title())
        ax.legend()
        save(fig, f"training_{metric}")
    dkt = predictions[selected]
    display = metrics.ConfusionMatrixDisplay.from_predictions(target, dkt >= thresholds.get(selected, .5), labels=[0, 1])
    save(display.figure_, "confusion_matrix")
    displays = [(CalibrationDisplay, "calibration")]
    if np.unique(target).size == 2:
        displays += [(metrics.RocCurveDisplay, "roc"), (metrics.PrecisionRecallDisplay, "precision_recall")]
    for plot, name in displays:
        fig, ax = plt.subplots()
        for model, values in predictions.items():
            plot.from_predictions(target, values, name=model, ax=ax)
        save(fig, name)
    fig, ax = plt.subplots()
    chart = np.arange(len(scores))
    for index, metric in enumerate(("accuracy", "f1", "roc_auc")):
        ax.bar(chart + (index - 1) * .25, [result[metric] or 0 for result in scores.values()],
               width=.25, label=metric)
    ax.set(ylim=(0, 1), xticks=chart, xticklabels=list(scores))
    ax.legend()
    ax.tick_params(axis="x", labelrotation=25)
    save(fig, "model_comparison")
    aggregate_reports(output.parent)


def aggregate_reports(directory):
    reports = {}
    for path in sorted(directory.glob("*/metrics.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        if "subject" in document and document.get("models"):
            reports[document["subject"]] = document
    if not reports:
        return
    (directory / "metrics.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    columns = ["accuracy", "precision", "recall", "f1", "roc_auc", "log_loss", "binary_crossentropy", "brier",
               "balanced_accuracy", "pr_auc"]
    with (directory / "model_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["subject", "dataset", "model", *columns])
        writer.writeheader()
        for subject, document in reports.items():
            writer.writerows(dict(subject=subject, dataset=document["dataset"], model=name, **scores)
                             for name, scores in document["models"].items())
