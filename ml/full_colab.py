"""Bounded-memory full archive training for the standalone Colab notebook."""
from collections import defaultdict
from contextlib import closing
import csv
import hashlib
import io
from itertools import groupby, islice
import json
from math import isfinite
from pathlib import Path
import sqlite3
import zipfile

import keras
import numpy as np

from ml.dataset import rows
from ml.evaluate import report, score
from ml.kt_features import History, arrays
from ml.kt_v3_model import build
from ml.preprocess_assistments import interactions
from ml.preprocess import stable_student_key
from ml.tune_kt import threshold

ARCHITECTURES = ("lstm", "lstm_attention", "sakt", "akt")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class Assistments:
    def __init__(self, raw, cache):
        self.path = cache
        digest = sha256(raw)
        with closing(sqlite3.connect(cache)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS source (sha256 TEXT PRIMARY KEY)")
            if db.execute("SELECT sha256 FROM source").fetchone() == (digest,):
                return
            db.execute("DELETE FROM source")
            db.execute("DROP TABLE IF EXISTS events")
            db.execute("""CREATE TABLE events (student TEXT, question TEXT, skill TEXT, ord REAL,
                       seconds REAL, correct INTEGER, UNIQUE(student, question, skill, ord, correct))""")
            with raw.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
                db.executemany("INSERT OR IGNORE INTO events VALUES (?, ?, ?, ?, ?, ?)", (
                    (f"assistments:{student}", f"assistments:{question}",
                     f"assistments:{skill}" if skill else "", order, seconds, correct)
                    for student, question, skill, order, seconds, _, _, correct in
                    interactions(csv.DictReader(stream), raw.name, None)))
            db.execute("CREATE INDEX by_student ON events(student, ord)")
            db.execute("INSERT INTO source VALUES (?)", (digest,))

    def students(self):
        with closing(sqlite3.connect(self.path)) as db:
            return [row[0] for row in db.execute("SELECT DISTINCT student FROM events ORDER BY student")]

    def events(self, student):
        with closing(sqlite3.connect(self.path)) as db:
            for question, skill, order, seconds, correct in db.execute(
                    "SELECT question,skill,ord,seconds,correct FROM events WHERE student=? ORDER BY ord,rowid",
                    (student,)):
                yield dict(question_id=question, skill_id=skill or None, timestamp=order,
                           response_time=seconds, is_correct=correct, boundary=order)


class EdNet:
    def __init__(self, archive, contents):
        self.archive = zipfile.ZipFile(archive)
        self.files = {f"ednet:{Path(info.filename).stem}": info
                      for info in self.archive.infolist()
                      if info.filename.endswith(".csv") and Path(info.filename).stem[1:].isdigit()
                      and Path(info.filename).stem.startswith("u")}
        with zipfile.ZipFile(contents) as source:
            name = next(name for name in source.namelist() if Path(name).name == "questions.csv")
            with io.TextIOWrapper(source.open(name), encoding="utf-8-sig") as stream:
                self.questions = {r["question_id"]: (r["correct_answer"].lower(), r.get("tags") or None)
                                  for r in csv.DictReader(stream)}

    def students(self):
        return list(self.files)

    def events(self, student):
        events = {}
        with io.TextIOWrapper(self.archive.open(self.files[student]), encoding="utf-8-sig") as stream:
            for raw in csv.DictReader(stream):
                question = raw.get("question_id")
                answer = (raw.get("user_answer") or "").lower()
                key, skill = self.questions.get(question, ("", None))
                if not key or answer not in "abcd" or len(answer) != 1:
                    continue
                try:
                    given = int(raw["timestamp"]) / 1000
                    bundle = int(raw["solving_id"])
                except (KeyError, ValueError, TypeError):
                    continue
                try:
                    duration = float(raw["elapsed_time"]) / 1000
                    if not (isfinite(duration) and duration >= 0):
                        duration = None
                except (KeyError, ValueError, TypeError):
                    duration = None
                correct = int(key == answer)
                events.setdefault((given, question, correct), dict(
                    question_id=f"ednet:{question}", skill_id=f"ednet:{skill}" if skill else None,
                    timestamp=given, boundary=bundle, response_time=duration, is_correct=correct))
        return sorted(events.values(), key=lambda row: (row["boundary"], row["timestamp"]))

    def __getitem__(self, student):
        return {(row["timestamp"], row["question_id"]): row["boundary"] for row in self.events(student)}


def reference_vocabulary(provider, students, dataset):
    skills, questions = set(), set()
    difficulty = {key: defaultdict(lambda: [0, 0]) for key in ("skill_id", "question_id")}
    for student in students:
        for row in provider.events(student):
            for key in difficulty:
                value = row[key]
                if value:
                    observed = difficulty[key][value]
                    observed[0] += row["is_correct"]
                    observed[1] += 1
    skills.update(difficulty["skill_id"])
    questions.update(difficulty["question_id"])
    if dataset == "ednet":
        # Public item keys and skill tags are fixed metadata, not response labels.
        questions.update(f"ednet:{key}" for key in provider.questions)
        skills.update(f"ednet:{skill}" for _, skill in provider.questions.values() if skill)
    vocab = {"skill_id": {value: i for i, value in enumerate(sorted(skills), 2)},
             "question_id": {value: i for i, value in enumerate(sorted(questions), 2)}, "topic_id": {}}
    return dict(schema=2, protocol="full_colab", dataset=dataset, vocabularies=vocab,
                skills=vocab["skill_id"], difficulty={key: dict(value) for key, value in difficulty.items()})


def stream_batches(provider, students, config, length, batch, counters):
    buckets = {}
    for student in students:
        history = History(config, length)
        contributed = False
        for _, group in groupby(provider.events(student), key=lambda row: row["boundary"]):
            bundle = list(group)
            for record in bundle:
                if history.sequence or contributed:
                    encoded = history.encode(record)
                    used = max(8, 8 * ((min(length, len(history.sequence)) + 7) // 8))
                    bucket = buckets.setdefault(used, [])
                    bucket.append((encoded, record["is_correct"]))
                    counters["targets"] += 1
                    counters["correct"] += record["is_correct"]
                    if len(bucket) == batch:
                        yield pack(bucket, used)
                        bucket.clear()
                contributed = True
            for record in bundle:
                history.add(record)
        if len(history.sequence) >= 2:
            counters["students"] += 1
            counters["actions"] += len(history.sequence)
    for used, bucket in buckets.items():
        if bucket:
            yield pack(bucket, used)


def pack(bucket, used):
    x, y = zip(*bucket)
    sequence, target, context = zip(*x)
    return [np.asarray([row[:used] for row in sequence]), np.asarray(target),
            np.asarray(context)], np.asarray(y, np.float32)


def probabilities(model, data):
    x, y, _ = data
    return model.predict(list(x), batch_size=256, verbose=0).ravel(), y


def checkpoint(model, folder, state):
    # Immutable numbered checkpoints leave the previous state usable after a disconnect.
    name = f"shard-{state['next']}.keras"
    stage = folder / f".pending-{name}"
    model.save(stage)
    stage.replace(folder / name)
    pending = folder / ".state.pending"
    pending.write_text(json.dumps(state), encoding="utf-8")
    pending.replace(folder / "state.json")


def train_complete(provider, source, frozen, expected_sha, output, source_paths, length=100,
                   shard_size=10000, max_shards=None, seed=42):
    if sha256(frozen) != expected_sha:
        raise ValueError("Frozen validation/test file differs from the baseline.")
    subject = "english" if source == "ednet" else "mathematics"
    output.mkdir(parents=True, exist_ok=True)
    groups = {}
    for row in rows(frozen):
        if groups.setdefault(row["student_id"], row["split"]) != row["split"]:
            raise ValueError("A learner occurs in more than one split.")
    validation = {student for student, group in groups.items() if group == "validation"}
    test = {student for student, group in groups.items() if group == "test"}
    all_students = provider.students()
    if len(all_students) < (780000 if source == "ednet" else 4217):
        raise ValueError("The requested full source appears to be a subset.")
    if not (validation | test) <= set(all_students):
        raise ValueError("Raw archive does not contain the frozen holdout students.")
    train_pool = set(all_students) - validation - test
    reference = {student for student in train_pool if stable_student_key(student, 79)[0] < 8}
    training = sorted(train_pool - reference, key=lambda student: stable_student_key(student, seed))
    assert not set(training) & (validation | test | reference)
    fingerprint = dict(original_sha=expected_sha, files=[sha256(path) for path in source_paths],
                       length=length, shard_size=shard_size, seed=seed)
    state_path = output / "state.json"
    config_path = output / "features.json"
    before = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else None
    if before and before["fingerprint"] != fingerprint:
        raise ValueError("Resume requires the same datasets and training options.")
    if before:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        params = before["params"]
        model = keras.models.load_model(output / f"shard-{before['next']}.keras")
        state = before
    else:
        config = reference_vocabulary(provider, sorted(reference), source)
        config.update(subject=subject, original_sha256=expected_sha, length=length)
        config_path.write_text(json.dumps(config), encoding="utf-8")
    sessions = provider if source == "ednet" else None
    valid = arrays(frozen, config, length, validation.__contains__, sessions=sessions)
    if not before:
        choices = {}
        sample = training[:512]
        for architecture in ARCHITECTURES:
            keras.backend.clear_session()
            keras.utils.set_random_seed(seed)
            params = dict(architecture=architecture, embedding=24, units=48, length=length,
                          learning_rate=.001, dropout=.2)
            model = build(config, params)
            for inputs, labels in islice(stream_batches(provider, sample, config, length, 256,
                                                        dict(targets=0, correct=0, students=0, actions=0)), 80):
                model.train_on_batch(inputs, labels)
            p, y = probabilities(model, valid)
            decision = threshold(y, p)
            choices[architecture] = dict(params=params, validation=score(y, p, decision))
        selected = max(choices.values(), key=lambda val: (
            val["validation"]["accuracy"], val["validation"]["roc_auc"]))
        params = selected["params"]
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model = build(config, params)
        state = dict(fingerprint=fingerprint, params=params, next=0,
                     counts=dict(targets=0, correct=0, students=0, actions=0), screened=choices,
                     history={k: [] for k in ("loss", "accuracy", "val_loss", "val_accuracy")})
        checkpoint(model, output, state)
    runs = 0
    while state["next"] < len(training):
        begin = state["next"]
        end = min(begin + shard_size, len(training))
        model.reset_metrics()
        train_stats = None
        for inputs, labels in stream_batches(provider, training[begin:end], config, length, 512, state["counts"]):
            train_stats = model.train_on_batch(inputs, labels, return_dict=True)
        p, y = probabilities(model, valid)
        validation_score = score(y, p, .5)
        if train_stats:
            for key in ("loss", "accuracy"):
                state["history"][key].append(float(train_stats[key]))
            state["history"]["val_loss"].append(validation_score["log_loss"])
            state["history"]["val_accuracy"].append(validation_score["accuracy"])
        state["next"] = end
        checkpoint(model, output, state)
        runs += 1
        print(f"Full pass: {end:,}/{len(training):,} eligible learner files; {state['counts']['targets']:,} targets", flush=True)
        if max_shards and runs >= max_shards and end < len(training):
            return None
    p, y = probabilities(model, valid)
    cutoff = threshold(y, p)
    name = params["architecture"]
    config.update(architecture=name, validation=score(y, p, cutoff), threshold=cutoff)
    # Test responses are first read for scoring only after the architecture and threshold are frozen.
    data = arrays(frozen, config, length, test.__contains__, sessions=sessions)
    predicted, target = probabilities(model, data)
    if len(target) != (2566 if source == "ednet" else 3401):
        raise ValueError("The frozen test target count changed.")
    majority = float(state["counts"]["correct"] * 2 >= state["counts"]["targets"])
    report(target, {"majority_class": np.full(len(target), majority), name: predicted},
           state["history"], output, config, {name: cutoff}, name)
    model.save(output / "dkt.keras")
    (output / "metadata.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    evidence = dict(completed=True, eligible_training_learners=len(training), reference_learners=len(reference),
                    observed_learners=len(all_students), counts=state["counts"], screened=state["screened"],
                    model_sha256=sha256(output / "dkt.keras"))
    (output / "full_run.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return evidence
