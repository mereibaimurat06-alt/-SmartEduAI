import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def explore(source, path, output):
    evidence = pd.read_json(path, lines=True)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary = dict(interactions=len(evidence), students=int(evidence.student_id.nunique()),
                   questions=int(evidence.question_id.nunique()), skills=int(evidence.skill_id.nunique()),
                   accuracy=float(evidence.is_correct.mean()),
                   subjects=evidence.subject_id.value_counts().to_dict(),
                   splits=evidence.groupby("split").student_id.nunique().to_dict())
    stats_path = output / "dataset_statistics.json"
    statistics = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    statistics[source] = summary
    stats_path.write_text(json.dumps(statistics, indent=2), encoding="utf-8")

    def save(series, name, kind="bar"):
        values = series.dropna()
        if values.empty:
            return
        fig, ax = plt.subplots(figsize=(8, 4))
        values.plot(kind=kind, ax=ax, title=name.replace("_", " ").title())
        fig.savefig(figures / f"{source}_{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    save(evidence.subject_id.value_counts(), "subjects")
    counts = pd.DataFrame(statistics).T[["students", "questions"]]
    for column in counts:
        fig, ax = plt.subplots(figsize=(7, 4))
        counts[column].plot.bar(ax=ax, color="#2457a7", rot=0, ylabel=column.title())
        fig.savefig(figures / f"datasets_{column}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    save(evidence.is_correct.value_counts().sort_index(), "correctness")
    save(evidence.response_time, "response_time", "hist")
    save(evidence.groupby("student_id").is_correct.mean(), "student_accuracy", "hist")
    save(evidence.groupby("student_id").size(), "sequence_length", "hist")
    save(evidence.groupby("skill_id").is_correct.agg(["size", "mean"]).nlargest(15, "size")["mean"], "skills")
    position = evidence.groupby("student_id").cumcount()
    save(evidence.groupby(position.where(position < 50)).is_correct.mean(), "accuracy_by_attempt", "line")
    save(evidence.difficulty.value_counts().sort_index(), "difficulty")
    numeric = evidence[["is_correct", "response_time", "previous_accuracy", "previous_attempts",
                        "average_response_time", "topic_mastery"]].dropna(axis=1, how="all")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(numeric.corr(), annot=True, vmin=-1, vmax=1, cmap="vlag", ax=ax)
    fig.savefig(figures / f"{source}_correlation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    explore(args.source, args.data or Path("data/processed") / f"{args.source}.jsonl", args.reports)
