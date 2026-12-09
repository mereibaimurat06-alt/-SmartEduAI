import json
from collections import Counter, deque
from itertools import groupby

import numpy as np


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def fit_config(path, length, source, subject):
    counts = Counter()
    measured, total, squared = 0, 0.0, 0.0
    for row in rows(path):
        if row["split"] != "train":
            continue
        if row["skill_id"]:
            counts[row["skill_id"]] += 1
        seconds = row["response_time"]
        if seconds is not None and np.isfinite(seconds) and seconds >= 0:
            value = np.log1p(seconds)
            measured += 1
            total += value
            squared += value * value
    mean = total / measured if measured else 0
    scale = max(1e-6, (max(0, squared / measured - mean ** 2)) ** .5) if measured else 1
    return dict(schema=1, subject=subject, dataset=source, length=length,
                skills={skill: i for i, skill in enumerate(sorted(counts), 2)}, response_mean=mean,
                response_scale=scale)


def features(previous, target, config):
    length = config["length"]
    selected = list(previous)[-length:]
    matrix = np.zeros((length, 7), dtype=np.float32)
    if not selected:
        matrix[0] = (1, 0, 0, target, 0, 0, 1)
        return matrix
    for index, (previous_skill, correct, seconds) in enumerate(selected):
        measured = seconds is not None and np.isfinite(seconds) and seconds >= 0
        value = (np.log1p(seconds) - config["response_mean"]) / config["response_scale"] if measured else 0
        matrix[index] = (1, previous_skill, 1 + correct, target, value, int(measured), 0)
    return matrix


def samples(path, split, config):
    vocab = config["skills"]
    for _, student_rows in groupby(rows(path), key=lambda row: row["student_id"]):
        previous = deque(maxlen=config["length"])
        for row in student_rows:
            if row["split"] != split:
                continue
            target = vocab.get(row["skill_id"], 1)
            if previous:
                yield features(previous, target, config), np.float32(row["is_correct"])
            previous.append((target, row["is_correct"], row["response_time"]))


def baseline_arrays(path, split, config):
    values, targets = [], []
    for _, student_rows in groupby(rows(path), key=lambda row: row["student_id"]):
        recent = deque(maxlen=config["length"])
        for row in student_rows:
            if row["split"] != split:
                continue
            if recent:
                values.append([(sum(recent) + 2) / (len(recent) + 4), len(recent),
                               float(row["skill_id"] in config["skills"])])
                targets.append(row["is_correct"])
            recent.append(row["is_correct"])
    return np.asarray(values), np.asarray(targets)