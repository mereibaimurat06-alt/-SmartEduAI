import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ml.dataset import samples
from ml.predict import SUBJECTS, bundle, load_model, predict_topic


def verify(subject, data, kt1_archive=None):
    directory, metadata = bundle(subject)
    if not metadata:
        raise ValueError(f"No trained model found for {subject}.")
    if metadata["schema"] == 2:
        from ml.dataset import rows
        from ml.kt_features import ednet_sessions, examples

        tests = {row["student_id"] for row in rows(data) if row["split"] == "test"}
        sessions = None
        if metadata.get("dataset") == "ednet":
            if kt1_archive is None:
                raise ValueError("The schema-2 EdNet smoke check requires --kt1-archive.")
            sessions = ednet_sessions(kt1_archive, tests)
        sample, label, _ = next(examples(data, metadata, metadata["length"], tests.__contains__, sessions=sessions))
        assert sample[0].shape == (metadata["length"], 5)
        model_inputs = [value[None, ...] for value in sample]
        shape = tuple(value.shape for value in sample)
    else:
        sample, label = next(samples(data, "test", metadata))
        assert sample.shape == (metadata["length"], 7)
        model_inputs = sample[None, ...]
        shape = sample.shape
    path = directory / "dkt.keras"
    model = load_model(path, path.stat().st_mtime_ns)
    score = float(model(model_inputs, training=False).numpy()[0, 0])
    assert 0 <= score <= 1 and label in (0, 1)
    assert predict_topic(subject, "unknown-topic", []) is None
    known = next(iter(metadata["skills"]))
    history = [SimpleNamespace(question=SimpleNamespace(topic_id="temporary-test-topic"),
                               correct=True, seconds=8.0)]
    with patch("ml.predict.verified_skills", return_value={"temporary-test-topic": known}):
        prediction = predict_topic(subject, "temporary-test-topic", history)
    assert prediction is not None and 0 <= prediction <= 1
    return (f"{subject}: saved model loaded, real test features {shape}, probability in [0, 1]. "
            "Inference service verified with an in-memory mapping.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("subject", choices=sorted(SUBJECTS))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--kt1-archive", type=Path)
    args = parser.parse_args()
    print(verify(args.subject, args.data, args.kt1_archive))
