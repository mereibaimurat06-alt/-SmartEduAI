"""Past-only features shared by training and inference."""
from collections import Counter, defaultdict
import csv
import io
from itertools import groupby
from math import isfinite, log1p
import zipfile

import numpy as np

from ml.dataset import rows
from ml.preprocess import stable_student_key


def fit_vocabulary(path, excluded, source):
    keys = ("skill_id", "question_id", "topic_id")
    counts = {key: Counter() for key in keys}
    refs = {key: defaultdict(lambda: [0, 0]) for key in keys[:2]}
    reference_students = set()
    for row in rows(path):
        student = row["student_id"]
        if student in excluded:
            continue
        reference = stable_student_key(student, 79)[0] < 32
        if reference:
            reference_students.add(student)
        for key in keys:
            value = row.get(key)
            if not value:
                continue
            counts[key][value] += 1
            if reference and key in refs:
                stats = refs[key][value]
                stats[0] += row["is_correct"]
                stats[1] += 1
    vocabs = {key: {value: index for index, value in enumerate(sorted(count), 2)}
              for key, count in counts.items()}
    return dict(schema=2, dataset=source, vocabularies=vocabs, skills=vocabs["skill_id"],
                difficulty={key: dict(table) for key, table in refs.items()}), reference_students


def elapsed(value):
    return log1p(max(0, min(value, 3600))) / 8 if value is not None and isfinite(value) else 0


def log_count(value):
    return log1p(value) / 8


def count_accuracy(correct, count):
    return (correct + 1) / (count + 2)


def difficulty(config, key, value):
    correct, count = config["difficulty"][key].get(value, (0, 0))
    return count_accuracy(correct, count), log_count(count)


class History:
    def __init__(self, config, length):
        self.config = config
        self.length = length
        self.sequence = []
        self.correct = 0
        self.skill = defaultdict(lambda: [0, 0])
        self.question = defaultdict(lambda: [0, 0])
        self.seconds_sum = 0
        self.seconds_count = 0
        self.last_time = None

    def encode(self, target, stored_length=None):
        vocab = self.config["vocabularies"]
        skill = target.get("skill_id")
        question = target.get("question_id")
        topic = target.get("topic_id")
        total = len(self.sequence)
        recent_correct = sum(item[2] - 1 for item in self.sequence[-5:])
        skill_correct, skill_count = self.skill[skill] if skill else (0, 0)
        item_correct, item_count = self.question[question] if question else (0, 0)
        timestamp = target.get("timestamp")
        gap = (max(0, timestamp - self.last_time)
               if self.config["dataset"] != "assistments" and timestamp is not None and self.last_time is not None
               else None)
        context = [
            count_accuracy(self.correct, total), log_count(total), log_count(total - self.correct),
            self.seconds_sum / max(1, self.seconds_count), log_count(self.seconds_count),
            count_accuracy(skill_correct, skill_count), log_count(skill_count),
            count_accuracy(item_correct, item_count), log_count(item_count),
            count_accuracy(recent_correct, min(5, total)),
            count_accuracy(recent_correct, min(5, total)) - count_accuracy(self.correct, total),
            elapsed(gap), float(gap is not None),
            *difficulty(self.config, "skill_id", skill), *difficulty(self.config, "question_id", question),
        ]
        inputs = np.zeros((stored_length or self.length, 5), dtype=np.float32)
        previous = self.sequence[-self.length:]
        if previous:
            inputs[:len(previous)] = previous
        else:
            inputs[0] = (1, 1, 0, 0, 1)
        target_ids = [vocab[key].get(value, 1) for key, value in
                      (("skill_id", skill), ("question_id", question), ("topic_id", topic))]
        return inputs, np.asarray(target_ids, np.int32), np.asarray(context, np.float32)

    def add(self, event):
        label = event["is_correct"]
        skill, question = event.get("skill_id"), event.get("question_id")
        duration = event.get("response_time")
        measured = duration is not None and isfinite(duration) and duration >= 0
        vocab = self.config["vocabularies"]
        self.sequence.append((vocab["skill_id"].get(skill, 1), vocab["question_id"].get(question, 1),
                              1 + label, elapsed(duration), 1 + int(measured)))
        self.correct += label
        self.seconds_sum += elapsed(duration) if measured else 0
        self.seconds_count += int(measured)
        for key, collection in ((skill, self.skill), (question, self.question)):
            if key:
                collection[key][0] += label
                collection[key][1] += 1
        self.last_time = event.get("timestamp")


def ednet_sessions(archive, students):
    """Join the official KT1 solving_id without changing the frozen target rows."""
    links = {}
    with zipfile.ZipFile(archive) as source:
        for name in source.namelist():
            stem = name.rsplit("/", 1)[-1].removesuffix(".csv")
            student = f"ednet:{stem}"
            if student not in students:
                continue
            record = {}
            with source.open(name) as binary, io.TextIOWrapper(binary, encoding="utf-8-sig") as stream:
                for row in csv.DictReader(stream):
                    key = (float(row["timestamp"]) / 1000, f'ednet:{row["question_id"]}')
                    record[key] = int(row["solving_id"])
            links[student] = record
    return links


def examples(path, config, length, accept, limit_per_student=None, sessions=None, spread=False):
    for student, events in groupby(rows(path), key=lambda row: row["student_id"]):
        if not accept(student):
            continue
        selected = None
        if spread and limit_per_student:
            events = list(events)
            eligible = len(events) - 1
            if eligible > limit_per_student:
                selected = {1 + (j * (eligible - 1)) // max(1, limit_per_student - 1)
                            for j in range(limit_per_student)}
        history = History(config, length)
        index = 0
        if sessions is not None:
            lookup = sessions[student]
            group_key = lambda row: lookup[(row["timestamp"], row["question_id"])]
        else:
            group_key = lambda row: row["timestamp"]
        for _, group in groupby(events, key=group_key):
            simultaneous = list(group)
            for row in simultaneous:
                if index > 0 and (index in selected if selected is not None else
                                  spread or limit_per_student is None or index <= limit_per_student):
                    yield history.encode(row), row["is_correct"], student
                index += 1
            for row in simultaneous:
                history.add(row)


def arrays(path, config, length, accept, limit_per_student=None, sessions=None, spread=False):
    features, labels, students = [], [], set()
    for inputs, label, student in examples(path, config, length, accept, limit_per_student, sessions, spread):
        features.append(inputs)
        labels.append(label)
        students.add(student)
    sequences, targets, context = zip(*features)
    return (np.asarray(sequences), np.asarray(targets), np.asarray(context)), np.asarray(labels), len(students)
