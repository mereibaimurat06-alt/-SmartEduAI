import argparse
import csv
import hashlib
import io
import json
import random
import sqlite3
import zipfile
from collections import defaultdict
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

from ml import preprocess_assistments, preprocess_ednet, preprocess_junyi

ADAPTERS = {"assistments": preprocess_assistments, "ednet": preprocess_ednet, "junyi": preprocess_junyi}
SUBJECTS = {"assistments": "mathematics", "junyi": "mathematics", "ednet": "english"}


@contextmanager
def csv_files(root):
    with ExitStack() as stack:
        files = []
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() == ".zip":
                archive = stack.enter_context(zipfile.ZipFile(path))
                for name in archive.namelist():
                    if name.lower().endswith(".csv"):
                        files.append((name, lambda arc=archive, member=name: io.TextIOWrapper(
                            arc.open(member), encoding="utf-8-sig", errors="replace", newline="")))
            elif path.suffix.lower() == ".csv":
                files.append((path.name, lambda file=path: file.open(
                    encoding="utf-8-sig", errors="replace", newline="")))
        yield files


def split_students(ids, seed=42):
    students = sorted(set(ids))
    if len(students) < 7:
        raise ValueError("At least seven students with valid interactions are required.")
    random.Random(seed).shuffle(students)
    train_stop = int(len(students) * .70)
    validation_stop = int(len(students) * .85)
    return {student: "train" if index < train_stop else "validation" if index < validation_stop else "test"
            for index, student in enumerate(students)}


def stable_student_key(student, seed):
    return hashlib.blake2b(f"{seed}:{student}".encode(), digest_size=12).digest()


def convert(source, root, output, limit=1000, seed=42, max_events=0):
    raw = root / source
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_suffix(".staging.sqlite")
    with closing(sqlite3.connect(staging)) as connection, connection:
        connection.execute("DROP TABLE IF EXISTS events")
        connection.execute("""CREATE TABLE events (
            student TEXT, question TEXT, skill TEXT, event_time REAL, seconds REAL,
            answer TEXT, expected TEXT, label INTEGER, UNIQUE(student, question, skill, event_time, label))""")
        with csv_files(raw) as files:
            question_metadata = {}
            if source == "ednet":
                for name, reader in files:
                    if Path(name).name.lower() == "questions.csv":
                        with reader() as stream:
                            question_metadata = preprocess_ednet.metadata(csv.DictReader(stream))
                        break
                if not question_metadata:
                    raise ValueError("EdNet Contents questions.csv is missing.")
            logs = [(name, reader) for name, reader in files if (
                Path(name).name.lower().startswith("u") if source == "ednet" else
                "problemlog_original" in name.lower() if source == "junyi" else
                "skill" in name.lower())]
            if source == "ednet" and limit:
                # Some source files have no usable labels after the question join.
                scan_limit = limit + max(20, limit // 50)
                logs = sorted(logs, key=lambda pair: stable_student_key(Path(pair[0]).stem, seed))[:scan_limit]
            for name, reader in logs:
                with reader() as stream:
                    events = ADAPTERS[source].interactions(csv.DictReader(stream), name, question_metadata)
                    connection.executemany("INSERT OR IGNORE INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                        (student, q or "", skill or "", time, seconds, answer, expected, label)
                        for student, q, skill, time, seconds, answer, expected, label in events
                    ))
        students = [row[0] for row in connection.execute("SELECT DISTINCT student FROM events")]
        if limit:
            students = sorted(students, key=lambda student: stable_student_key(student, seed))[:limit]
        groups = split_students(students, seed)
        connection.execute("CREATE INDEX IF NOT EXISTS by_student ON events(student, event_time)")
        partial = output.with_suffix(".partial")
        with partial.open("w", encoding="utf-8") as target:
            for student in sorted(groups):
                attempts, correct, duration, measured = 0, 0, 0.0, 0
                mastery = defaultdict(lambda: [0, 0])
                query = "SELECT DISTINCT * FROM events WHERE student=? ORDER BY event_time, rowid LIMIT ?"
                for _, question, skill, timestamp, seconds, answer, expected, label in connection.execute(query, (student, max_events or -1)):
                    topic_correct, topic_count = mastery[skill]
                    accuracy = correct / attempts if attempts else None
                    row = dict(dataset_source=source, student_id=f"{source}:{student}",
                               subject_id=SUBJECTS[source], topic_id=None,
                               skill_id=f"{source}:{skill}" if skill else None,
                               question_id=f"{source}:{question}" if question else None, grade_level=None,
                               difficulty=None, timestamp=timestamp, response_time=seconds, user_answer=answer,
                               correct_answer=expected, is_correct=label, previous_accuracy=accuracy,
                               previous_attempts=attempts, average_response_time=duration / measured if measured else None,
                               error_rate=1-accuracy if accuracy is not None else None,
                               topic_mastery=topic_correct/topic_count if topic_count and skill else None,
                               learning_progress=None, split=groups[student])
                    target.write(json.dumps(row, ensure_ascii=False) + "\n")
                    attempts += 1
                    correct += label
                    if seconds is not None and seconds >= 0:
                        duration += seconds
                        measured += 1
                    mastery[skill] = [topic_correct + label, topic_count + 1]
        partial.replace(output)
    staging.unlink()


def main():
    parser = argparse.ArgumentParser(description="Build a chronological knowledge tracing dataset")
    parser.add_argument("source", choices=ADAPTERS)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--students", type=int, default=1000, help="0 uses the full dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-events", type=int, default=0, help="Maximum chronological interactions per student, 0 for all")
    args = parser.parse_args()
    if args.students < 0 or args.max_events < 0:
        parser.error("--students and --max-events must be 0 or positive")
    output = args.output or Path("data/processed") / f"{args.source}.jsonl"
    convert(args.source, args.raw, output, args.students, args.seed, args.max_events)
    print(output)


if __name__ == "__main__":
    main()
