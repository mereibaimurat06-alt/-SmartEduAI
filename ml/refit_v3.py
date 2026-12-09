"""Continue the ASSISTments finalist on every eligible training target."""
import argparse
import json
import shutil
from pathlib import Path

import keras
import numpy as np

from ml.dataset import rows
from ml.evaluate import report, score
from ml.kt_features import arrays, fit_vocabulary
from ml.train_v3 import crop, disk_batches
from ml.tune_kt import audit, threshold


def refit(original, expanded, prior, output, epochs):
    config = json.loads((prior / "metadata.json").read_text(encoding="utf-8"))
    if config["dataset"] != "assistments":
        raise ValueError("This local refit targets ASSISTments.")
    groups, _ = audit(original)
    holdouts = {student for student, split in groups.items() if split != "train"}
    rebuilt, references = fit_vocabulary(expanded, holdouts, "assistments")
    if any(rebuilt[key] != config[key] for key in ("vocabularies", "difficulty")):
        raise ValueError("Feature statistics differ from the checkpoint.")
    training = {row["student_id"] for row in rows(expanded)} - holdouts - references
    assert not training & (holdouts | references)
    validation = {student for student in holdouts if groups[student] == "validation"}
    test = holdouts - validation
    length = config["length"]
    output.mkdir(parents=True, exist_ok=True)
    validation_inputs, y_valid, _ = arrays(original, config, length, validation.__contains__)
    validation_inputs = crop(validation_inputs, length)
    keras.utils.set_random_seed(42)
    model = keras.models.load_model(prior / "dkt.keras", compile=False)
    model.compile(optimizer=keras.optimizers.AdamW(.0004, weight_decay=.0001, clipnorm=1),
                  loss="binary_crossentropy", metrics=["accuracy"])
    data, targets, contributors, majority = disk_batches(
        expanded, config, length, training.__contains__, None, None, output, 512, 42)
    print(f"Full refit: {contributors} learners, {targets} targets.", flush=True)
    checkpoint = output / "checkpoint.keras"
    history = model.fit(data, validation_data=(validation_inputs, y_valid), epochs=epochs, verbose=2, callbacks=[
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True),
    ]).history
    model = keras.models.load_model(checkpoint, compile=False)
    probabilities = model.predict(validation_inputs, batch_size=256, verbose=0).ravel()
    cutoff = threshold(y_valid, probabilities)
    result = score(y_valid, probabilities, cutoff)
    print("Full refit validation", result, flush=True)
    name = "full_bilstm_attention"
    config.update(architecture=name, threshold=cutoff, validation=result)
    test_inputs, target, _ = arrays(original, config, length, test.__contains__)
    prediction = model.predict(crop(test_inputs, length), batch_size=256, verbose=0).ravel()
    report(target, {"majority_class": np.full(len(target), majority), name: prediction},
           history, output, config, {name: cutoff}, name)
    shutil.copyfile(checkpoint, output / "dkt.keras")
    (output / "metadata.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    experiment = json.loads((prior / "experiment.json").read_text(encoding="utf-8"))
    experiment.update(selected=name, target_cap=0, expanded_training_contributors=contributors,
                      expanded_training_predictions=targets, refit=True, refit_history=history)
    (output / "experiment.json").write_text(json.dumps(experiment, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("original", "expanded", "prior", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    refit(**vars(parser.parse_args()))