"""Run a validation-only Optuna study and retain the original test targets."""
import argparse
import csv
import io
import hashlib
import json
import shutil
import zipfile
from contextlib import ExitStack
from itertools import groupby
from datetime import datetime, timezone
from pathlib import Path

import keras
import numpy as np
import optuna
import tensorflow as tf

from ml.dataset import rows
from ml.evaluate import report, score
from ml.kt_features import arrays, examples, fit_vocabulary
from ml.kt_v3_model import ARCHITECTURES, build
from ml.preprocess import SUBJECTS, stable_student_key
from ml.tune_kt import audit, threshold

SIGNATURE = ((tf.TensorSpec((None, None, 5), tf.float32), tf.TensorSpec((None, 3), tf.int32),
              tf.TensorSpec((None, 17), tf.float32)), tf.TensorSpec((None,), tf.float32))


class EdNetArchive:
    def __init__(self, path):
        if path is None:
            raise ValueError("--kt1-archive is required for EdNet bundle boundaries.")
        self.archive = zipfile.ZipFile(path)

    def __getitem__(self, student):
        with self.archive.open(f"KT1/{student.partition(':')[2]}.csv") as entry:
            with io.TextIOWrapper(entry, encoding="utf-8-sig") as csv_file:
                return {(float(r["timestamp"]) / 1000, f'ednet:{r["question_id"]}'): int(r["solving_id"])
                        for r in csv.DictReader(csv_file)}


def disk_batches(path, config, length, accepts, limit, sessions, folder, batch, seed):
    """Bucket on disk so a full run does not allocate one padded array per target."""
    records = {}
    contributors = set()
    positive, total = 0, 0
    with ExitStack() as context:
        for (sequence, target, history), label, student in examples(
                path, config, length, accepts, limit, sessions, spread=True):
            used = min(length, 8 * ((int(np.count_nonzero(sequence[:, 4])) + 7) // 8))
            if used not in records:
                file = folder / f"bucket-{used}.bin"
                records[used] = [file, context.enter_context(file.open("wb")), 0]
            row = np.concatenate((sequence[:used].ravel(), target, history, [label])).astype(np.float32)
            records[used][1].write(row.tobytes())
            records[used][2] += 1
            positive += label
            total += 1
            contributors.add(student)
    mappings = {used: np.memmap(file, mode="r", dtype=np.float32, shape=(count, used * 5 + 21))
                for used, (file, _, count) in records.items()}
    rng = np.random.default_rng(seed)
    steps = sum((len(table) + batch - 1) // batch for table in mappings.values())

    def generate():
        locations = []
        for used, table in mappings.items():
            indices = rng.permutation(len(table))
            locations.extend((used, indices[i:i + batch]) for i in range(0, len(indices), batch))
        for index in rng.permutation(len(locations)):
            used, rows = locations[index]
            table = mappings[used][rows]
            end = used * 5
            yield (table[:, :end].reshape(-1, used, 5), table[:, end:end+3].astype(np.int32),
                   table[:, end+3:-1]), table[:, -1]

    data = tf.data.Dataset.from_generator(generate, output_signature=SIGNATURE)
    data = data.apply(tf.data.experimental.assert_cardinality(steps)).prefetch(1)
    return data, total, len(contributors), float(positive * 2 >= total)


def length_view(inputs, length):
    sequence, target, context = inputs
    sequence = sequence[:, :length] if sequence.shape[1] <= length else sequence
    if sequence.shape[1] > length:
        counts = np.count_nonzero(sequence[:, :, 4], axis=1)
        offsets = np.maximum(counts - length, 0)
        sequence = sequence[np.arange(len(sequence))[:, None], offsets[:, None] + np.arange(length)]
    return sequence, target, context


def ordered_batches(data, batch, seed):
    inputs, labels, _ = data
    sequence, target, context = inputs
    counts = np.count_nonzero(sequence[:, :, 4], axis=1)
    batches = []
    rng = np.random.default_rng(seed)
    for length in range(8, sequence.shape[1] + 8, 8):
        members = np.flatnonzero((counts > length - 8) & (counts <= length))
        rng.shuffle(members)
        for start in range(0, len(members), batch):
            batches.append((length, members[start:start + batch]))

    def batches_for_epoch():
        for index in rng.permutation(len(batches)):
            length, members = batches[index]
            yield (sequence[members, :length], target[members], context[members]), labels[members].astype(np.float32)

    data = tf.data.Dataset.from_generator(batches_for_epoch, output_signature=SIGNATURE)
    return data.apply(tf.data.experimental.assert_cardinality(len(batches))).prefetch(1)


def crop(inputs, length):
    sequence, target, context = length_view(inputs, length)
    used = int(np.max(np.count_nonzero(sequence[:, :, 4], axis=1)))
    return sequence[:, :used], target, context


def run(source, original, expanded, output, kt1_archive=None, trials=20, screen_epochs=3,
        final_epochs=30, screen_students=700, screen_targets=12, final_targets=0, seed=42):
    subject = SUBJECTS[source]
    frozen_hash = hashlib.sha256(original.read_bytes()).hexdigest()
    baseline_package = Path("models") / subject
    saved_config = json.loads((baseline_package / "metadata.json").read_text(encoding="utf-8"))
    if saved_config["processed_sha256"] != frozen_hash:
        raise ValueError("Frozen grading file hash does not match v1/v2.")
    groups, labels_by_split = audit(original)
    validation = {user for user, split in groups.items() if split == "validation"}
    test = {user for user, split in groups.items() if split == "test"}
    config, reference = fit_vocabulary(expanded, validation | test, source)
    available = sorted({row["student_id"] for row in rows(expanded)}, key=lambda x: stable_student_key(x, seed))
    training = set(available) - validation - test - reference
    screening = {user for user in available if user in training}
    screening = set(sorted(screening, key=lambda x: stable_student_key(x, seed))[:screen_students])
    assert not training & (validation | test | reference) and not validation & test
    # Only build the bundle lookup for participants in this run.
    sessions = EdNetArchive(kt1_archive) if source == "ednet" else None
    folder = output / subject
    folder.mkdir(parents=True, exist_ok=True)
    config.update(subject=subject, protocol="v3", original_sha256=frozen_hash,
                  trained_at=datetime.now(timezone.utc).isoformat())
    with expanded.open("rb") as stream:
        config["expanded_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"{subject}: {len(available)} available, {len(training)} eligible, {len(reference)} reference", flush=True)

    screen = arrays(expanded, config, 200, screening.__contains__, screen_targets, sessions, spread=True)
    valid = arrays(original, config, 200, validation.__contains__, sessions=sessions)

    def fit(params, label, data, epochs):
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model = build(config, params)
        artifact = folder / f"{label}.keras"
        context = crop(valid[0], params["length"])
        callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
                     keras.callbacks.ModelCheckpoint(artifact, monitor="val_loss", save_best_only=True),
                     keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2)]
        batches = data if isinstance(data, tf.data.Dataset) else ordered_batches(data, params["batch"], seed)
        history = model.fit(batches, validation_data=(context, valid[1]),
                            epochs=epochs, callbacks=callbacks, verbose=2).history
        model = keras.models.load_model(artifact, compile=False)
        predictions = model.predict(context, batch_size=256, verbose=0).ravel()
        cutoff = threshold(valid[1], predictions)
        return artifact, history, cutoff, score(valid[1], predictions, cutoff)

    def objective(trial):
        params = {
            "architecture": trial.suggest_categorical("architecture", list(ARCHITECTURES)),
            "length": trial.suggest_categorical("length", [50, 100, 200]),
            "units": trial.suggest_categorical("units", [32, 48, 64]),
            "embedding": trial.suggest_categorical("embedding", [12, 24, 32]),
            "batch": trial.suggest_categorical("batch", [128, 256, 512]),
            "learning_rate": trial.suggest_categorical("learning_rate", [.0004, .001, .002]),
            "dropout": trial.suggest_categorical("dropout", [.1, .2, .35]),
        }
        _, history, cutoff, result = fit(params, f"trial-{trial.number}",
                                        (length_view(screen[0], params["length"]), *screen[1:]), screen_epochs)
        trial.set_user_attr("threshold", cutoff)
        trial.set_user_attr("validation", result)
        trial.set_user_attr("history", history)
        return result["accuracy"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    for index, architecture in enumerate(ARCHITECTURES):
        for repeat in range(2):
            study.enqueue_trial(dict(architecture=architecture, length=[50, 100, 200][(index + repeat) % 3],
                                     units=32, embedding=12 if repeat == 0 else 24,
                                     batch=256 if repeat == 0 else 512,
                                     learning_rate=.002 if repeat == 0 else .001,
                                     dropout=.2 if repeat == 0 else .35))
    study.optimize(objective, n_trials=max(trials, 10))
    best = study.best_trial
    del screen
    params = best.params
    final, sample_count, contributors, majority = disk_batches(
        expanded, config, params["length"], training.__contains__, final_targets or None,
        sessions, folder, params["batch"], seed)
    finalist, history, cutoff, result = fit(params, "expanded", final, final_epochs)
    del final
    completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    variants = []
    for architecture in ARCHITECTURES:
        champion = max((trial for trial in completed if trial.params["architecture"] == architecture),
                       key=lambda trial: trial.value)
        variants.append((architecture, folder / f"trial-{champion.number}.keras", champion.params,
                         champion.user_attrs["threshold"], champion.user_attrs["validation"],
                         champion.user_attrs["history"]))
    variants.append(("expanded_" + params["architecture"], finalist, params, cutoff, result, history))
    winner = max(variants, key=lambda item: (item[4]["accuracy"], item[4]["roc_auc"]))
    print(f"{subject}: selected {winner[0]} with validation accuracy {winner[4]['accuracy']}", flush=True)

    # This is the first use of test features. Selection and thresholds are now frozen.
    test_inputs, target, _ = arrays(original, config, 200, test.__contains__, sessions=sessions)
    frozen_targets = [row["is_correct"] for student, records in groupby(
        rows(original), key=lambda row: row["student_id"]) if student in test for row in list(records)[1:]]
    np.testing.assert_array_equal(target, frozen_targets)
    if sessions is not None:
        sessions.archive.close()
    predictions = {"majority_class": np.full(len(target), majority)}
    thresholds = {}
    for name, artifact, candidate, cutoff, _, _ in variants:
        model = keras.models.load_model(artifact, compile=False)
        predictions[name] = model.predict(crop(test_inputs, candidate["length"]), batch_size=256, verbose=0).ravel()
        thresholds[name] = cutoff
    config.update(length=winner[2]["length"], architecture=winner[0], threshold=winner[3],
                  parameters=winner[2], validation=winner[4])
    report(target, predictions, winner[5], folder, config, thresholds, winner[0])
    shutil.copyfile(winner[1], folder / "dkt.keras")
    (folder / "metadata.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    validation_results = {name: metric for name, _, _, _, metric, _ in variants}
    evidence = dict(selected=winner[0], available_students=len(available), eligible_train_students=len(training),
                    expanded_training_contributors=contributors, expanded_training_predictions=sample_count,
                    screened_students=screen_students, target_cap=final_targets, reference_students=len(reference),
                    cohorts={name: list(groups.values()).count(name) for name in ("train", "validation", "test")},
                    original_label_counts=labels_by_split, variants=validation_results,
                    trials=[dict(params=t.params, **t.user_attrs) for t in completed])
    (folder / "experiment.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=("assistments", "ednet"))
    for name in ("original", "expanded", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--kt1-archive", type=Path)
    for name, default in {"trials": 20, "screen-epochs": 3, "final-epochs": 30, "screen-students": 700,
                          "screen-targets": 12, "final-targets": 0}.items():
        parser.add_argument("--" + name, type=int, default=default)
    run(**vars(parser.parse_args()))
