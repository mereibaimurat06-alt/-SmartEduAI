"""Evaluate a frozen test target once and aggregate predictions by skill."""
import argparse
from collections import defaultdict
from contextlib import closing
import csv
import hashlib
import io
from itertools import groupby
import json
from pathlib import Path
import zipfile

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from ml.dataset import rows
from ml.kt_features import arrays
from ml.predict import ROOT, bundle, load_model, read_json


class BundleIndex:
    def __init__(self, archive):
        self.archive = archive

    def __getitem__(self, student):
        name = f"KT1/{student.partition(':')[2]}.csv"
        with io.TextIOWrapper(self.archive.open(name), encoding="utf-8-sig") as stream:
            return {(int(row["timestamp"]) / 1000, f'ednet:{row["question_id"]}'): int(row["solving_id"])
                    for row in csv.DictReader(stream)}


def groups_for(source, key):
    if source == "ednet" and key:
        prefix, _, tags = key.partition(":")
        return [(key, "tag_set")] + [(f"{prefix}:{tag}", "tag") for tag in set(tags.split(";")) if tag]
    return [(key or f"{source}:unknown", "skill")]


def inventory(source, contents):
    names = {}
    if source == "assistments":
        with contents.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("skill_id"):
                    key = (f'assistments:{row["skill_id"]}', "skill")
                    names[key] = row.get("skill_name") or names.get(key, "")
    else:
        with zipfile.ZipFile(contents) as archive:
            entry = next(name for name in archive.namelist() if Path(name).name == "questions.csv")
            with io.TextIOWrapper(archive.open(entry), encoding="utf-8-sig") as stream:
                for row in csv.DictReader(stream):
                    if row.get("tags"):
                        for key in groups_for(source, "ednet:" + row["tags"]):
                            names[key] = key[0].partition(":")[2]
    return names


def summarize(keys, labels, predicted, cutoff, names):
    bins = defaultdict(list)
    for index, entries in enumerate(keys):
        for key in entries:
            bins[key].append(index)
    result = []
    for key in sorted(set(names) | set(bins)):
        selected = bins[key]
        count = len(selected)
        actual = labels[selected]
        probability = predicted[selected]
        both = np.unique(actual).size == 2
        decisions = probability >= cutoff
        result.append(dict(skill=key[0], grouping=key[1], name=names.get(key, ""), test_actions=count,
                           positive=int(actual.sum()), accuracy=float(accuracy_score(actual, decisions)) if count else None,
                           f1=float(f1_score(actual, decisions, zero_division=0)) if count else None,
                           roc_auc=float(roc_auc_score(actual, probability)) if both else None))
    return result


def evaluate(subject, frozen, raw_catalog, output, kt1=None, candidate=None):
    if candidate is None:
        directory, metadata = bundle(subject)
    else:
        directory, metadata = candidate, read_json(candidate / "metadata.json")
    if metadata.get("schema") != 2:
        raise ValueError("Skill evaluation requires a registered schema-2 model.")
    with frozen.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["original_sha256"]:
            raise ValueError("Frozen test file differs from the selected model benchmark.")
    dataset = metadata["dataset"]
    test = {row["student_id"] for row in rows(frozen) if row["split"] == "test"}
    source_rows = [event for student, group in groupby(rows(frozen), key=lambda row: row["student_id"])
                   if student in test for event in list(group)[1:]]
    labels = np.asarray([event["is_correct"] for event in source_rows])

    def probabilities(path, config, sessions):
        inputs, targets, _ = arrays(frozen, config, config["length"], test.__contains__, sessions=sessions)
        np.testing.assert_array_equal(labels, targets)
        sequence, target, context = inputs
        if config.get("protocol") in {"v3", "full_colab"}:
            used = np.max(np.count_nonzero(sequence[:, :, 4], axis=1))
            sequence = sequence[:, :used]
        artifact = path / "dkt.keras"
        return load_model(artifact, artifact.stat().st_mtime_ns).predict(
            [sequence, target, context], batch_size=128, verbose=0).ravel()

    if dataset == "ednet":
        if kt1 is None:
            raise ValueError("Supply the original KT1 archive containing the benchmark students.")
        with closing(zipfile.ZipFile(kt1)) as archive:
            predicted = probabilities(directory, metadata, BundleIndex(archive))
    else:
        predicted = probabilities(directory, metadata, None)
        weight = metadata.get("blend_v3_weight")
        if weight:
            prior = ROOT / "reports" / "kt_v2" / subject
            predicted = weight * predicted + (1 - weight) * probabilities(
                prior, read_json(prior / "metadata.json"), None)
    cutoff = metadata["threshold"]
    overall = float(accuracy_score(labels, predicted >= cutoff))
    saved = read_json(directory / "metrics.json")
    expected = saved["models"][saved["selected_model"]]["accuracy"]
    if abs(overall - expected) > .001 or len(labels) != saved["test_predictions"]:
        raise ValueError(f"Evaluation did not reproduce the recorded benchmark: {overall} versus {expected}.")
    names = inventory(dataset, raw_catalog)
    rows_out = summarize([groups_for(dataset, event["skill_id"]) for event in source_rows],
                         labels, predicted, cutoff, names)
    output.mkdir(parents=True, exist_ok=True)
    result = dict(subject=subject, dataset=dataset, architecture=metadata["architecture"],
                  model_path=str((directory / "dkt.keras").resolve()),
                  model_mtime_ns=(directory / "dkt.keras").stat().st_mtime_ns,
                  test_actions=len(labels), accuracy=overall, threshold=cutoff, skills=rows_out)
    (output / f"{subject}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output / f"{subject}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    print(subject, len(rows_out), "groups;", sum(row["test_actions"] > 0 for row in rows_out),
          "with test support; accuracy", overall, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("subject", choices=("mathematics", "english"))
    for field in ("frozen", "raw-catalog", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--kt1", type=Path)
    parser.add_argument("--candidate", type=Path)
    evaluate(**vars(parser.parse_args()))
