"""Validation-only probability blend of the frozen v2 model and v3 finalist."""
import argparse
import json
import shutil
from pathlib import Path

import keras

from ml.evaluate import score
from ml.kt_features import arrays
from ml.preprocess import SUBJECTS
from ml.train_v3 import EdNetArchive, crop
from ml.tune_kt import audit, threshold


def blend(source, original, artifacts, kt1_archive):
    subject = SUBJECTS[source]
    old_path = Path("reports/kt_v2") / subject
    new_path = artifacts / subject
    candidates = [old_path, new_path]
    metadata = [json.loads((path / "metadata.json").read_text(encoding="utf-8")) for path in candidates]
    if metadata[0]["original_sha256"] != metadata[1]["original_sha256"]:
        raise ValueError("Original validation/test sets differ.")
    study = json.loads((new_path / "experiment.json").read_text(encoding="utf-8"))
    groups, _ = audit(original)
    archive = EdNetArchive(kt1_archive) if source == "ednet" else None
    models = [keras.models.load_model(path / "dkt.keras", compile=False) for path in candidates]

    def probabilities(split):
        accepts = lambda student: groups[student] == split
        result = []
        for index, (model, meta) in enumerate(zip(models, metadata, strict=True)):
            inputs, target, _ = arrays(original, meta, meta["length"], accepts, sessions=archive)
            inputs = crop(inputs, meta["length"]) if index else inputs
            result.append(model.predict(inputs, batch_size=256, verbose=0).ravel())
        return result, target

    (prior, current), target = probabilities("validation")
    scored = {}
    for weight in (0, .25, .5, .75, 1):
        probability = prior * (1 - weight) + current * weight
        cutoff = threshold(target, probability)
        scored[weight] = dict(threshold=cutoff, metrics=score(target, probability, cutoff))
    def rank(weight):
        metric = scored[weight]["metrics"]
        return metric["accuracy"], metric["roc_auc"]
    weight = max(scored, key=rank)
    (new_path / "blend_validation.json").write_text(json.dumps(scored, indent=2), encoding="utf-8")
    print(subject, "validation blend weight", weight, scored[weight]["metrics"]["accuracy"], flush=True)
    if weight in (0, 1):
        return

    cutoff = scored[weight]["threshold"]
    (prior, current), test_target = probabilities("test")
    blended = score(test_target, prior * (1 - weight) + current * weight, cutoff)
    if archive is not None:
        archive.archive.close()
    output = new_path / "blend"
    output.mkdir(exist_ok=True)
    name = "v2_v3_blend"
    config = dict(metadata[1], architecture=name, blend_v3_weight=weight,
                  threshold=cutoff, validation=scored[weight]["metrics"])
    report = json.loads((new_path / "metrics.json").read_text(encoding="utf-8"))
    report.update(selected_model=name)
    report["models"][name] = blended
    report["thresholds"][name] = cutoff
    shutil.copyfile(new_path / "dkt.keras", output / "dkt.keras")
    (output / "metadata.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "experiment.json").write_text(json.dumps(study, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=("assistments", "ednet"))
    for name in ("original", "artifacts"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--kt1-archive", type=Path)
    blend(**vars(parser.parse_args()))