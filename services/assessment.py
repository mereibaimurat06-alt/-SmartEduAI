import unicodedata
from fractions import Fraction

from flask import abort
from flask_login import current_user
from sqlalchemy.exc import IntegrityError

from database import Answer, Assignment, Attempt, Enrollment, Question, Topic, now
from extensions import db
from services.adaptive_learning import next_question, topics_for
from services.localization import translate

KINDS = {"diagnostic", "adaptive", "topic", "section", "final", "review", "assigned"}
MANUAL = {"open", "code", "analysis"}


def permitted_topic(topic_id):
    topic = db.session.get(Topic, topic_id) if isinstance(topic_id, str) else None
    if topic is None or topic.id not in {item.id for item in topics_for(current_user)}:
        abort(404)
    return topic


def owned_attempt(attempt_id):
    attempt = db.session.get(Attempt, attempt_id) if type(attempt_id) is int else None
    if attempt is None or attempt.student_id != current_user.id:
        abort(404)
    return attempt


def append_question(attempt):
    question = next_question(attempt)
    if question:
        attempt.items.append(Answer(position=len(attempt.items) + 1, question_id=question.id, question=question))


def start(topic_id, kind, assignment_id=None, count=9):
    topic = permitted_topic(topic_id)
    if not isinstance(kind, str) or kind not in KINDS or type(count) is not int or not 1 <= count <= 30:
        abort(400)
    if kind == "assigned":
        assignment = db.session.get(Assignment, assignment_id) if type(assignment_id) is int else None
        if (assignment is None or assignment.topic_id != topic.id or
                db.session.get(Enrollment, (assignment.class_id, current_user.id)) is None):
            abort(404)
        count = len(assignment.question_ids)
    elif assignment_id is not None:
        abort(400)
    attempt = Attempt(student_id=current_user.id, topic=topic, kind=kind, limit=count,
                      assignment_id=assignment_id)
    db.session.add(attempt)
    db.session.flush()
    for _ in range(1 if kind == "adaptive" else count):
        append_question(attempt)
    if not attempt.items:
        abort(409)
    if kind != "adaptive":
        attempt.limit = len(attempt.items)
    db.session.commit()
    return attempt


def normalized(value):
    return unicodedata.normalize("NFKC", value).strip().casefold()


def grade(question, value):
    if question.kind in MANUAL:
        return None
    if question.kind == "numeric":
        try:
            return Fraction(value.strip().replace(",", ".")) == Fraction(question.correct)
        except (ValueError, ZeroDivisionError):
            return False
    if question.kind == "multiple":
        return set(value) == set(question.correct)
    if question.kind == "fill":
        return normalized(value) in {normalized(option) for option in question.correct}
    return value == question.correct


def save(attempt, position, value):
    if attempt.finished_at or type(position) is not int or not 1 <= position <= len(attempt.items):
        abort(409)
    item = attempt.items[position - 1]
    if attempt.kind == "adaptive" and item.answered_at:
        abort(409)
    kind = item.question.kind
    if kind in {"multiple", "order"}:
        valid = isinstance(value, list) and len(value) <= 30 and all(
            isinstance(choice, str) and len(choice) <= 40 for choice in value)
    elif kind == "match":
        valid = isinstance(value, dict) and len(value) <= 30 and all(
            isinstance(choice, str) and len(choice) <= 40 for choice in value.values())
    else:
        valid = isinstance(value, str) and 0 < len(value.strip()) <= 4000
    if not valid:
        abort(400)
    if kind in {"single", "boolean", "image", "multiple", "order"}:
        choices = translate("question", item.question_id).get("options", {})
        selected = value if isinstance(value, list) else [value]
        if any(choice not in choices for choice in selected) or len(set(selected)) != len(selected):
            abort(400)
    if kind == "match":
        content = translate("question", item.question_id)
        if set(value) != set(content.get("pairs", {})) or set(value.values()) - set(content["options"]):
            abort(400)
    item.value = value
    item.answered_at = now()
    if item.shown_at and item.seconds is None:
        item.seconds = (item.answered_at - item.shown_at).total_seconds()
    item.correct = grade(item.question, value)
    if attempt.kind == "adaptive" and len(attempt.items) < attempt.limit:
        db.session.flush()
        append_question(attempt)
    try:
        db.session.commit()
    except IntegrityError:
        db.session.rollback()
        abort(409)
    return item


def finish(attempt):
    if not attempt.finished_at:
        attempt.finished_at = now()
        db.session.commit()
    return attempt


def summary(attempt):
    return {"id": attempt.id, "kind": attempt.kind, "topic": attempt.topic_id,
            "total": len(attempt.items), "correct": sum(item.correct is True for item in attempt.items),
            "wrong": sum(item.correct is False for item in attempt.items),
            "pending": sum(item.answered_at is not None and item.correct is None for item in attempt.items),
            "unanswered": sum(item.answered_at is None for item in attempt.items)}


def public_question(item):
    content = translate("question", item.question_id)
    return {"id": item.question_id, "position": item.position, "type": item.question.kind,
            "difficulty": item.question.difficulty, "prompt": content["prompt"],
            "options": content["options"], "pairs": content.get("pairs", {}),
            "language": content["language"], "answer": item.value}
