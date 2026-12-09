"""Verify completed candidates and publish only a validation improvement."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from ml.dataset import rows
from ml.predict import SUBJECTS
from ml.preprocess import stable_student_key
from ml.verify import verify


def rank(scores):
    return scores["accuracy"], scores["roc_auc"]


def count_actions(path, original):
    holdouts = {row["student_id"] for row in rows(original) if row["split"] != "train"}
    contributors = {}
    for row in rows(path):
        student = row["student_id"]
        if student not in holdouts and stable_student_key(student, 79)[0] >= 32:
            contributors[student] = contributors.get(student, 0) + 1
    return sum(count for count in contributors.values() if count >= 2)


def publish(artifacts, original_root, expanded_root, kt1_archive, workspace_reports, subjects=("mathematics", "english")):
    release_file = workspace_reports / "kt_v3_release.json"
    summary_file = workspace_reports / "kt_v3_summary.json"
    release = json.loads(release_file.read_text()) if release_file.is_file() else {}
    summary = json.loads(summary_file.read_text()) if summary_file.is_file() else {}
    for subject in subjects:
        standalone = (artifacts / subject).resolve()
        standalone_report = json.loads((standalone / "metrics.json").read_text(encoding="utf-8"))
        completed = [standalone]
        for variant in ("blend", "full"):
            candidate = standalone / variant
            if all((candidate / name).is_file() for name in ("metadata.json", "metrics.json", "experiment.json", "dkt.keras")):
                completed.append(candidate)
        path = max(completed, key=lambda candidate: rank(
            json.loads((candidate / "metadata.json").read_text(encoding="utf-8"))["validation"]))
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        report = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        experiment = json.loads((path / "experiment.json").read_text(encoding="utf-8"))
        prior = json.loads((workspace_reports / "kt_v2" / subject / "metadata.json").read_text())
        prior_report = json.loads((workspace_reports / "kt_v2" / subject / "metrics.json").read_text())
        if (metadata.get("protocol") != "v3" or metadata["architecture"] != report["selected_model"]
                or metadata["original_sha256"] != prior["original_sha256"]
                or report["test_predictions"] != prior_report["test_predictions"]):
            raise ValueError(f"Noncomparable or incomplete artifact for {subject}.")
        dataset = metadata["dataset"]
        original = original_root / f"{dataset}.jsonl"
        with patch("ml.verify.bundle", return_value=(path, metadata)), patch("ml.predict.bundle",
                                                                         return_value=(path, metadata)):
            verification = verify(subject, original, kt1_archive if dataset == "ednet" else None)
        candidate_is_better = rank(metadata["validation"]) > rank(prior["validation"])
        if candidate_is_better:
            release[subject] = str(path)
        else:
            release.pop(subject, None)
        summary[subject] = {
            "active_version": "v3" if candidate_is_better else "v2",
            "v3_architecture": report["selected_model"],
            "v3_standalone_architecture": standalone_report["selected_model"],
            "blend_weight": metadata.get("blend_v3_weight"),
            "available_students": experiment["available_students"],
            "eligible_train_students": experiment["eligible_train_students"],
            "training_contributors": experiment["expanded_training_contributors"],
            "train_actions_in_contributor_histories": count_actions(expanded_root / f"{dataset}.jsonl", original),
            "training_targets_for_expanded_candidate": experiment["expanded_training_predictions"],
            "trial_count": len(experiment["trials"]),
            "validation_v2": prior["validation"],
            "validation_v3": metadata["validation"],
            "test_v2": prior_report["models"][prior_report["selected_model"]],
            "test_v3": report["models"][report["selected_model"]],
            "test_v3_standalone": standalone_report["models"][standalone_report["selected_model"]],
            "test_predictions": report["test_predictions"],
            "majority_class": report["models"]["majority_class"],
            "artifact_directory": str(path),
            "verification": verification,
        }
        full = standalone / "full"
        if full in completed:
            full_report = json.loads((full / "metrics.json").read_text(encoding="utf-8"))
            full_experiment = json.loads((full / "experiment.json").read_text(encoding="utf-8"))
            summary[subject]["full_refit"] = {
                "training_targets": full_experiment["expanded_training_predictions"],
                "test": full_report["models"][full_report["selected_model"]],
                "validation": json.loads((full / "metadata.json").read_text(encoding="utf-8"))["validation"],
            }
        print(subject, "active", summary[subject]["active_version"], flush=True)
    for path, payload in ((summary_file, summary), (release_file, release)):
        stage = path.with_suffix(".pending")
        stage.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        stage.replace(path)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for argument in ("artifacts", "original-root", "expanded-root", "kt1-archive", "workspace-reports"):
        parser.add_argument("--" + argument, type=Path, required=True)
    parser.add_argument("--subjects", choices=sorted(SUBJECTS), nargs="+", default=sorted(SUBJECTS))
    publish(**vars(parser.parse_args()))
