from pathlib import PurePosixPath
from math import isfinite


def metadata(rows):
    return {row["question_id"]: (row.get("correct_answer", "").lower(), row.get("tags"))
            for row in rows}


def interactions(rows, filename, questions):
    student = PurePosixPath(filename).stem
    for row in rows:
        question = row.get("question_id")
        correct, skill = questions.get(question, ("", None))
        answer = (row.get("user_answer") or "").lower()
        if not correct or answer not in {"a", "b", "c", "d"}:
            continue
        try:
            timestamp = float(row["timestamp"]) / 1000
        except (KeyError, TypeError, ValueError):
            continue
        if not isfinite(timestamp):
            continue
        try:
            duration = float(row.get("elapsed_time")) / 1000
        except (TypeError, ValueError):
            duration = None
        if duration is not None and (not isfinite(duration) or duration < 0):
            duration = None
        yield student, question, skill, timestamp, duration, answer, correct, int(answer == correct)
