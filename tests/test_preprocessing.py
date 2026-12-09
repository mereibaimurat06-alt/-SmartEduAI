import csv
import json
import zipfile

from ml.preprocess import convert, split_students


def test_student_split_disjoint_and_repeatable():
    ids = [f"s{i}" for i in range(100)]
    splits = split_students(ids)
    assert list(splits.values()).count("train") == 70
    assert list(splits.values()).count("validation") == 15
    assert list(splits.values()).count("test") == 15
    assert splits == split_students(reversed(ids))


def test_assistments_adapter_chronology(tmp_path):
    directory = tmp_path / "assistments"
    directory.mkdir()
    path = directory / "skill-builder.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("user_id", "problem_id", "skill_id", "order_id", "correct", "original"))
        for student in range(10):
            writer.writerow((student, 2, 10, 2, 1, 1))
            writer.writerow((student, 1, 10, 1, 0, 1))
            writer.writerow((student, 1, 10, 1, 0, 1))
            writer.writerow((student, 3, 10, 3, 1, 0))
    output = tmp_path / "out.jsonl"
    convert("assistments", tmp_path, output)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 20
    assert rows[0]["previous_accuracy"] is None
    assert rows[1]["previous_accuracy"] == 0
    assert rows[1]["previous_attempts"] == 1
    assert rows[1]["topic_mastery"] == 0
    assert rows[0]["student_id"].startswith("assistments:")
    assert rows[0]["split"] == rows[1]["split"]


def test_ednet_zip_with_question_metadata(tmp_path):
    directory = tmp_path / "ednet"
    directory.mkdir()
    with zipfile.ZipFile(directory / "kt1.zip", "w") as archive:
        for student in range(10):
            archive.writestr(f"KT1/u{student}.csv", "timestamp,question_id,user_answer,elapsed_time\n1000,q1,b,2000\n")
    with zipfile.ZipFile(directory / "contents.zip", "w") as archive:
        archive.writestr("contents/questions.csv", "question_id,correct_answer,tags\nq1,b,9;10\n")
    output = tmp_path / "out.jsonl"
    convert("ednet", tmp_path, output)
    row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert row["is_correct"] == 1
    assert row["skill_id"] == "ednet:9;10"
    assert row["response_time"] == 2


def test_junyi_adapter_missing_question_id(tmp_path):
    directory = tmp_path / "junyi"
    directory.mkdir()
    path = directory / "junyi_ProblemLog_original.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("user_id", "exercise", "time_done", "time_taken", "correct"))
        for student in range(10):
            writer.writerow((student, "addition", 1700000000000000, 7, "true"))
    output = tmp_path / "out.jsonl"
    convert("junyi", tmp_path, output)
    row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert row["question_id"] is None
    assert row["skill_id"] == "junyi:addition"
    assert row["is_correct"] == 1
