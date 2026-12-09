"""Tune on the original validation cohort and evaluate on the original test rows."""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml.dataset import baseline_arrays, fit_config, rows, samples
from ml.evaluate import report, score
from ml.kt_features import arrays, ednet_sessions, fit_vocabulary
from ml.kt_model import ARCHITECTURES, build
from ml.preprocess import SUBJECTS, stable_student_key


def threshold(target, predicted):
    candidates = sorted(set(np.linspace(.05, .95, 181)) | {.5})
    return float(max(candidates, key=lambda value: (
        np.mean((predicted >= value) == target), -abs(value - .5))))


def audit(original):
    membership, counts = {}, {}
    for row in rows(original):
        student, split = row["student_id"], row["split"]
        if membership.setdefault(student, split) != split:
            raise ValueError(f"Student overlaps splits: {student}")
        pair = split, int(row["is_correct"])
        counts[pair] = counts.get(pair, 0) + 1
    return membership, {f"{group}_{label}": count for (group, label), count in counts.items()}


def run(source, original, expanded, output, work, trials, screen_epochs, final_epochs, screen_students,
        final_students, max_train_events, kt1_archive=None, seed=42, recover_history=None):
    import keras
    import optuna

    from ml.predict import load_model

    subject = SUBJECTS[source]
    legacy = Path("models") / subject / "dkt.keras"
    legacy_metadata = json.loads(legacy.with_name("metadata.json").read_text(encoding="utf-8"))
    with original.open("rb") as stream:
        original_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    with expanded.open("rb") as stream:
        expanded_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if legacy_metadata["processed_sha256"] != original_sha256:
        raise ValueError("The supplied holdout file differs from the original experiment.")
    membership, label_counts = audit(original)
    validation = {student for student, split in membership.items() if split == "validation"}
    test = {student for student, split in membership.items() if split == "test"}
    assert not validation & test
    config, references = fit_vocabulary(expanded, validation | test, source)
    assert not references & (validation | test)
    eligible = sorted({row["student_id"] for row in rows(expanded)} - validation - test - references,
                      key=lambda student: stable_student_key(student, seed))
    screening = set(eligible[:screen_students] if screen_students else eligible)
    training = set(eligible[:final_students] if final_students else eligible)
    assert not training & (test | validation | references)
    config.update(subject=subject, trained_at=datetime.now(timezone.utc).isoformat(),
                  original_sha256=original_sha256, expanded_sha256=expanded_sha256)
    sessions = None
    if source == "ednet":
        kt1_archive = kt1_archive or expanded.parent / "ednet" / "kt1.zip"
        sessions = ednet_sessions(kt1_archive, training | screening | validation | test)
        config["feedback_protocol"] = "Previous completed solving bundles only"
    path = output / subject
    path.mkdir(parents=True, exist_ok=True)
    work = work / subject
    work.mkdir(parents=True, exist_ok=True)
    print(subject, "eligible", len(eligible), "screen", len(screening), "final", len(training),
          "reference", len(references), flush=True)
    recovered = json.loads(recover_history.read_text(encoding="utf-8")) if recover_history else {}

    def fit(params, epochs, train_features, valid_features, label):
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        checkpoint = work / f"{label}.keras"
        if label in recovered:
            model = keras.models.load_model(checkpoint, compile=False)
            history = recovered[label]
        else:
            model = build(config, params)
            callbacks = [
                keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=.5),
                keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True),
            ]
            history = model.fit(train_features[0], train_features[1], validation_data=valid_features[:2],
                                epochs=epochs, batch_size=params["batch"], callbacks=callbacks, verbose=2).history
            checkpoint.with_suffix(".history.json").write_text(json.dumps(history), encoding="utf-8")
        probabilities = model.predict(valid_features[0], batch_size=params["batch"], verbose=0).ravel()
        cutoff = threshold(valid_features[1], probabilities)
        result = score(valid_features[1], probabilities, cutoff)
        return checkpoint, history, cutoff, result

    def load_inputs(length, ids, max_events):
        return arrays(expanded, config, length, ids.__contains__, max_events, sessions)

    def frozen_inputs(length, ids):
        return arrays(original, config, length, ids.__contains__, sessions=sessions)

    cache = {}

    def objective(trial):
        params = dict(architecture=trial.suggest_categorical("architecture", list(ARCHITECTURES)),
                      units=trial.suggest_categorical("units", [64, 128, 256]),
                      embedding=trial.suggest_categorical("embedding", [32, 64, 128]),
                      batch=trial.suggest_categorical("batch", [32, 64, 128, 256]),
                      learning_rate=trial.suggest_categorical("learning_rate", [.0001, .0003, .001]),
                      dropout=trial.suggest_categorical("dropout", [.1, .2, .3, .4]),
                      length=trial.suggest_categorical("length", [50, 100, 200]),
                      optimizer=trial.suggest_categorical("optimizer", ["adam", "adamw"]))
        length = params["length"]
        if length not in cache:
            cache.clear()
            cache[length] = (load_inputs(length, screening, min(max_train_events, 18) if max_train_events else 18),
                             frozen_inputs(length, validation))
        checkpoint, history, cutoff, result = fit(params, screen_epochs, *cache[length], f"trial-{trial.number}")
        trial.set_user_attr("threshold", cutoff)
        trial.set_user_attr("validation", result)
        trial.set_user_attr("history", history)
        return result["accuracy"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    for architecture in ARCHITECTURES:
        study.enqueue_trial(dict(architecture=architecture, units=64, embedding=32, batch=256,
                                 learning_rate=.001, dropout=.2, length=50, optimizer="adam"))
    study.enqueue_trial(dict(architecture="gru_attention", units=64, embedding=64, batch=128,
                             learning_rate=.001, dropout=.1, length=50, optimizer="adamw"))
    study.enqueue_trial(dict(architecture="lstm", units=128, embedding=32, batch=128,
                             learning_rate=.0003, dropout=.3, length=100, optimizer="adam"))
    study.optimize(objective, n_trials=max(trials, len(ARCHITECTURES)))
    completed = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    cache.clear()
    best = study.best_trial
    params = best.params
    final_train = load_inputs(params["length"], training, max_train_events or None)
    final_sample_count = len(final_train[1])
    final_contributors = final_train[2]
    final_validation = frozen_inputs(params["length"], validation)
    checkpoint, history, cutoff, result = fit(params, final_epochs, final_train, final_validation, "expanded")
    print(subject, "expanded validation", result, flush=True)
    del final_train
    variants = []
    for architecture in ARCHITECTURES:
        trial = max((trial for trial in completed if trial.params["architecture"] == architecture),
                    key=lambda trial: trial.value)
        variants.append((architecture, work / f"trial-{trial.number}.keras", trial.params,
                         trial.user_attrs["threshold"], trial.user_attrs["validation"],
                         trial.user_attrs["history"]))
    variants.append(("expanded_" + params["architecture"], checkpoint, params, cutoff, result, history))
    selected = max(variants, key=lambda candidate: (candidate[4]["accuracy"], candidate[4]["roc_auc"]))
    print(subject, "selected", selected[0], flush=True)

    # Test features are first constructed after architecture, training run and threshold are frozen.
    legacy_config = fit_config(original, 50, source, subject)
    validation_x, validation_y = baseline_arrays(original, "validation", legacy_config)
    test_x, target = baseline_arrays(original, "test", legacy_config)
    validation_history, test_history = validation_x[:, 0], test_x[:, 0]
    if sessions is not None:
        validation_inputs, validation_labels, _ = frozen_inputs(params["length"], validation)
        test_inputs, test_labels, _ = frozen_inputs(params["length"], test)
        np.testing.assert_array_equal(validation_y, validation_labels)
        np.testing.assert_array_equal(target, test_labels)
        validation_history, test_history = validation_inputs[2][:, 0], test_inputs[2][:, 0]
    _, training_y = baseline_arrays(original, "train", legacy_config)
    majority = float(np.mean(training_y) >= .5)
    predictions = {"majority_class": np.full(len(target), majority), "historical_accuracy": test_history}
    thresholds = {"historical_accuracy": threshold(validation_y, validation_history)}
    old = load_model(legacy, legacy.stat().st_mtime_ns)
    old_x, old_y = zip(*samples(original, "test", legacy_config))
    np.testing.assert_array_equal(target, old_y)
    predictions["original_lstm"] = old.predict(np.asarray(old_x), batch_size=256, verbose=0).ravel()
    for name, artifact, candidate, decision, _, _ in variants:
        test_features, labels, _ = frozen_inputs(candidate["length"], test)
        np.testing.assert_array_equal(target, labels)
        model = keras.models.load_model(artifact, compile=False)
        predictions[name] = model.predict(test_features, batch_size=candidate["batch"], verbose=0).ravel()
        thresholds[name] = decision
    config.update(length=selected[2]["length"], architecture=selected[0], threshold=selected[3],
                  parameters=selected[2], validation=selected[4])
    report(target, predictions, selected[5], path, config, thresholds, selected[0])
    shutil.copyfile(selected[1], path / "dkt.keras")
    (path / "metadata.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    evidence = dict(selected=selected[0], expanded_training_students=len(training),
                    expanded_training_contributors=final_contributors, expanded_training_predictions=final_sample_count,
                    max_train_events=max_train_events, screening_epochs=screen_epochs, final_epoch_limit=final_epochs,
                    screening_students=len(screening), reference_students=len(references),
                    original_cohorts={split: list(membership.values()).count(split)
                                      for split in ("train", "validation", "test")},
                    original_label_counts=label_counts,
                    expanded_validation=result, variants={name: val for name, _, _, _, val, _ in variants},
                    trials=[dict(params=t.params, validation=t.user_attrs["validation"],
                                 threshold=t.user_attrs["threshold"], history=t.user_attrs["history"])
                            for t in completed])
    (path / "experiment.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=("assistments", "ednet"))
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/kt_v2"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--kt1-archive", type=Path)
    parser.add_argument("--recover-history", type=Path, help="Reuse matching completed checkpoints and logged histories.")
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--screen-epochs", type=int, default=5)
    parser.add_argument("--final-epochs", type=int, default=50)
    parser.add_argument("--screen-students", type=int, default=1000)
    parser.add_argument("--final-students", type=int, default=0)
    parser.add_argument("--max-train-events", type=int, default=40)
    args = parser.parse_args()
    run(**vars(args))
