import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from ml.preprocess import SUBJECTS


def train(path, source, models, reports, epochs=30, length=50, batch=64, seed=42):
    import joblib
    import numpy as np
    import tensorflow as tf

    from ml.baseline import evaluate_baselines
    from ml.dataset import baseline_arrays, fit_config, samples
    from ml.evaluate import report
    from ml.model import build

    subject = SUBJECTS[source]
    tf.keras.utils.set_random_seed(seed)
    config = fit_config(path, length, source, subject)
    with path.open("rb") as file:
        config["processed_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    config.update(seed=seed, batch_size=batch, epochs=epochs,
                  trained_at=datetime.now(timezone.utc).isoformat(), architecture="LSTM(128) → LSTM(64)")
    signature = (tf.TensorSpec((length, 7), tf.float32), tf.TensorSpec((), tf.float32))

    def dataset(split):
        data = tf.data.Dataset.from_generator(lambda: samples(path, split, config), output_signature=signature)
        if split == "train":
            data = data.shuffle(4096, seed=seed)
        return data.batch(batch).prefetch(tf.data.AUTOTUNE)

    train_x, train_y = baseline_arrays(path, "train", config)
    test_x, test_y = baseline_arrays(path, "test", config)
    if not len(test_y) or next(samples(path, "validation", config), None) is None:
        raise ValueError("Validation and test splits require at least one sequence with two interactions.")
    baseline, predictions = evaluate_baselines(train_x, train_y, test_x)
    output = models / subject
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.keras"
    model = build(config)
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                 tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2),
                 tf.keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True)]
    validation_count = sum(1 for _ in samples(path, "validation", config))
    train_data = dataset("train").apply(tf.data.experimental.assert_cardinality((len(train_y) + batch - 1) // batch))
    validation_data = dataset("validation").apply(
        tf.data.experimental.assert_cardinality((validation_count + batch - 1) // batch))
    history = model.fit(train_data, validation_data=validation_data,
                        epochs=epochs, callbacks=callbacks, shuffle=False, verbose=2).history
    test_data = dataset("test").apply(tf.data.experimental.assert_cardinality((len(test_y) + batch - 1) // batch))
    predictions["lstm"] = np.asarray(model.predict(test_data, verbose=0)).reshape(-1)
    report(test_y, predictions, history, reports / subject, config)
    model.save(output / "dkt.keras")
    joblib.dump(baseline, output / "logistic.joblib")
    (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (output / "metadata.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=SUBJECTS)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--length", type=int, default=50)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    train(args.data or Path("data/processed") / f"{args.source}.jsonl", args.source,
          args.models, args.reports, args.epochs, args.length, args.batch, args.seed)
