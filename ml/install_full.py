"""Register an unpacked, completed Colab export after validation-only comparison."""
import argparse
import hashlib
import json
from pathlib import Path

from ml.predict import ROOT, bundle, load_model, read_json

COUNTS = {"mathematics": (3401, "assistments", 4217), "english": (2566, "ednet", 780000)}


def validation_key(metadata):
    scores = metadata["validation"]
    return scores["accuracy"], scores["roc_auc"]


def install(directory):
    import numpy as np

    directory = directory.resolve()
    candidate = read_json(directory / "metadata.json")
    metrics = read_json(directory / "metrics.json")
    proof = read_json(directory / "full_run.json")
    subject = candidate.get("subject")
    if subject not in COUNTS:
        raise ValueError("Unknown model subject.")
    expected_count, source, min_learners = COUNTS[subject]
    _, incumbent = bundle(subject)
    model_file = directory / "dkt.keras"
    baseline = read_json(ROOT / "models" / subject / "metadata.json")
    if (candidate.get("protocol") != "full_colab" or candidate.get("schema") != 2
            or candidate.get("dataset") != source or metrics.get("subject") != subject
            or candidate.get("architecture") != metrics.get("selected_model")
            or not proof.get("completed") or proof.get("observed_learners", 0) < min_learners
            or proof.get("counts", {}).get("targets", 0) < 1
            or candidate.get("original_sha256") != baseline.get("processed_sha256")
            or metrics.get("test_predictions") != expected_count):
        raise ValueError("The export is incomplete or the frozen benchmark does not match.")
    with model_file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != proof.get("model_sha256"):
            raise ValueError("Model SHA-256 does not match the completed-run manifest.")
    model = load_model(model_file, model_file.stat().st_mtime_ns)
    history = np.zeros((1, candidate["length"], 5), np.float32)
    history[0, 0] = (1, 1, 1, 0, 1)
    probability = model([history, np.ones((1, 3), np.int32), np.zeros((1, 17), np.float32)],
                        training=False).numpy()
    if probability.shape != (1, 1) or not 0 <= float(probability[0, 0]) <= 1:
        raise ValueError("Inference contract did not pass.")
    if "validation" in incumbent and validation_key(candidate) <= validation_key(incumbent):
        print(f"{subject}: checkpoint verified. Current release has the better validation result.")
        return False
    manifest = ROOT / "reports" / "kt_full_release.json"
    release = read_json(manifest)
    release[subject] = str(directory)
    pending = manifest.with_suffix(".pending")
    pending.write_text(json.dumps(release, indent=2), encoding="utf-8")
    pending.replace(manifest)
    print(f"{subject}: activated the full-data model on validation evidence.")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    install(parser.parse_args().directory)