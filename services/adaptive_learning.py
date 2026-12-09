from collections import defaultdict
from datetime import datetime, timedelta, timezone

from flask import current_app
from pytz import timezone as named_timezone
from sqlalchemy import func, or_

from config import ROOT
from database import Answer, Attempt, GradeSubject, Question, StudyItem, Subject, Topic
from extensions import db
from services.localization import translate


def subjects_for(user):
    ids = db.select(GradeSubject.subject_id).where(
        GradeSubject.grade == user.grade,
        GradeSubject.language.in_(("*", user.school_language)),
        GradeSubject.track.in_(("*", user.track)),
    )
    return db.session.scalars(db.select(Subject).where(Subject.id.in_(ids)).order_by(Subject.id)).all()


def topics_for(user):
    ids = [subject.id for subject in subjects_for(user)]
    return db.session.scalars(db.select(Topic).where(
        Topic.grade == user.grade, Topic.subject_id.in_(ids)).order_by(Topic.term, Topic.id)).all()


def history(student_id, topic_id=None, include_active=False):
    query = (db.select(Answer).join(Attempt)
             .where(Attempt.student_id == student_id, Answer.correct.is_not(None))
             .order_by(Answer.answered_at, Answer.id))
    if include_active:
        query = query.where(or_(Attempt.finished_at.is_not(None), Attempt.kind == "adaptive"))
    else:
        query = query.where(Attempt.finished_at.is_not(None))
    if topic_id:
        query = query.where(Attempt.topic_id == topic_id)
    return db.session.scalars(query).all()


def stats(answers):
    total = len(answers)
    correct = sum(answer.correct for answer in answers)
    times = [answer.seconds for answer in answers if answer.seconds is not None]
    return {"attempted": total, "correct": correct, "wrong": total - correct,
            "accuracy": correct / total if total else None,
            "seconds": sum(times) / len(times) if times else None}


def profile(student_id):
    answers = history(student_id)
    topics, subjects, days = defaultdict(list), defaultdict(list), defaultdict(list)
    for answer in answers:
        topics[answer.question.topic_id].append(answer)
        subjects[answer.question.topic.subject_id].append(answer)
        local = answer.answered_at.replace(tzinfo=timezone.utc).astimezone(named_timezone("Asia/Qyzylorda"))
        days[local.date().isoformat()].append(answer)
    return dict(stats(answers), topics={key: stats(value) for key, value in topics.items()},
                subjects={key: stats(value) for key, value in subjects.items()},
                days={key: stats(value) for key, value in days.items()})


def recommendation(student_id, topic):
    previous = history(student_id, topic.id, include_active=True)
    # A neutral Beta(2, 2) prior prevents a single interaction from moving the level sharply.
    probability = (sum(answer.correct for answer in previous[-20:]) + 2) / (len(previous[-20:]) + 4)
    method = "rules"
    diagnostic_count = db.session.scalar(
        db.select(func.count(Answer.id)).join(Attempt).where(
            Attempt.student_id == student_id, Attempt.topic_id == topic.id,
            Attempt.kind == "diagnostic", Attempt.finished_at.is_not(None), Answer.correct.is_not(None)
        )
    )
    if diagnostic_count >= 3:
        from ml.predict import predict_topic
        prediction = predict_topic(topic.subject_id, topic.id, previous)
        if prediction is not None:
            probability, method = prediction, "lstm"
    level = 1 if probability < current_app.config["SUPPORT_THRESHOLD"] else (
        3 if probability >= current_app.config["EXTENSION_THRESHOLD"] else 2)
    return {"probability": probability, "method": method, "level": level, "observations": len(previous)}


def material(student_id, topic):
    result = recommendation(student_id, topic)
    content = translate("topic", topic.id)
    result.update(content)
    result["explanation"] = content["theory"][result["level"] - 1]
    if topic.id == "fractions" and result["method"] == "lstm":
        from ml.predict import read_json

        practice = read_json(ROOT / "data" / "curriculum" / "fractions_practice.json")
        if content["language"] in practice:
            result.update(practice[content["language"]][result["level"] - 1])
    return result


def study_plan(user):
    today = datetime.now(named_timezone("Asia/Qyzylorda")).date()
    ranked = [(topic, recommendation(user.id, topic)) for topic in topics_for(user)]
    ranked.sort(key=lambda item: item[1]["probability"])
    entries = []
    for index, (topic, result) in enumerate(ranked[:7]):
        item = db.session.get(StudyItem, (user.id, topic.id))
        scheduled = item.scheduled if item and item.scheduled else today + timedelta(days=index)
        entries.append({"id": topic.id, "title": translate("topic", topic.id)["title"],
                        "date": scheduled.isoformat(), "minutes": 15,
                        "completed": bool(item and item.completed_at), "method": result["method"]})
    return sorted(entries, key=lambda row: row["date"])


def next_question(attempt):
    query = db.select(Question).where(Question.topic_id == attempt.topic_id)
    seen = [item.question_id for item in attempt.items]
    if seen:
        query = query.where(Question.id.not_in(seen))
    if attempt.assignment_id:
        from database import Assignment
        ids = db.session.get(Assignment, attempt.assignment_id).question_ids
        return db.session.get(Question, ids[len(seen)]) if len(seen) < len(ids) else None
    candidates = db.session.scalars(query).all()
    if not candidates:
        return None
    if attempt.kind == "diagnostic":
        level = len(seen) % 3 + 1
    elif attempt.kind == "adaptive":
        level = recommendation(attempt.student_id, attempt.topic)["level"]
    else:
        level = 2
    used = db.session.execute(
        db.select(Answer.question_id, func.count(Answer.id)).join(Attempt)
        .where(Attempt.student_id == attempt.student_id).group_by(Answer.question_id)
    ).all()
    counts = dict(used)
    return min(candidates, key=lambda question: (abs(question.difficulty - level),
                                                  counts.get(question.id, 0), question.id))
