from flask import Blueprint, abort, jsonify, request
from flask_login import current_user, login_required

from database import Answer, Attempt, Question, Subject, Topic, User, now
from extensions import db
from ml.predict import status, metrics
from routes import role, set_language
from services import assessment
from services.adaptive_learning import material, profile, recommendation, study_plan, subjects_for, topics_for
from services.localization import translate

api = Blueprint("api", __name__, url_prefix="/api")


def payload():
    data = request.get_json()
    if not isinstance(data, dict):
        abort(400)
    return data


def topic_json(topic):
    return dict(id=topic.id, subject=topic.subject_id, grade=topic.grade, term=topic.term,
                title=translate("topic", topic.id).get("title"))


@api.get("/grades")
@login_required
def grades():
    return jsonify(list(range(1, 12)))


@api.get("/subjects")
@role("student")
def subjects():
    return jsonify([dict(id=subject.id, **translate("subject", subject.id))
                    for subject in subjects_for(current_user)])


@api.get("/subjects/<subject_id>/topics")
@role("student")
def topics(subject_id):
    if subject_id not in {subject.id for subject in subjects_for(current_user)}:
        abort(404)
    return jsonify([topic_json(topic) for topic in topics_for(current_user)
                    if topic.subject_id == subject_id])


@api.get("/topics/<topic_id>")
@role("student")
def topic(topic_id):
    return jsonify(topic_json(assessment.permitted_topic(topic_id)))


@api.get("/topics/<topic_id>/materials")
@role("student")
def materials(topic_id):
    return jsonify(material(current_user.id, assessment.permitted_topic(topic_id)))


@api.get("/questions")
@role("student")
def questions():
    attempt = assessment.owned_attempt(request.args.get("attempt", type=int))
    timestamp = now()
    for item in attempt.items:
        if not attempt.finished_at and item.shown_at is None:
            item.shown_at = timestamp
    db.session.commit()
    return jsonify([assessment.public_question(item) for item in attempt.items])


@api.post("/tests/start")
@role("student")
def start():
    data = payload()
    attempt = assessment.start(data.get("topic"), data.get("kind"), data.get("assignment"), data.get("count", 9))
    return jsonify(assessment.summary(attempt)), 201


@api.post("/tests/answer")
@role("student")
def answer():
    data = payload()
    attempt = assessment.owned_attempt(data.get("attempt"))
    item = assessment.save(attempt, data.get("position"), data.get("answer"))
    result = {"saved": True, "position": item.position, "available": len(attempt.items)}
    if attempt.kind == "review":
        result.update(correct=item.correct, explanation=translate("question", item.question_id).get("explanation"))
    return jsonify(result)


@api.post("/tests/finish")
@role("student")
def finish():
    return jsonify(assessment.summary(assessment.finish(assessment.owned_attempt(payload().get("attempt")))))


@api.post("/diagnostic/submit")
@role("student")
def diagnostic():
    attempt = assessment.owned_attempt(payload().get("attempt"))
    if attempt.kind != "diagnostic":
        abort(409)
    return jsonify(assessment.summary(assessment.finish(attempt)))


@api.get("/tests/<int:attempt_id>/results")
@role("student")
def result(attempt_id):
    attempt = assessment.owned_attempt(attempt_id)
    if not attempt.finished_at:
        abort(409)
    return jsonify(dict(assessment.summary(attempt), feedback=[
        dict(id=item.question_id, correct=item.correct,
             explanation=translate("question", item.question_id).get("explanation"),
             expected=item.question.correct if item.question.kind not in assessment.MANUAL else None)
        for item in attempt.items]))


@api.post("/predict")
@role("student")
def predict():
    return jsonify(recommendation(current_user.id, assessment.permitted_topic(payload().get("topic"))))


@api.post("/materials/generate")
@role("student")
def generate():
    return jsonify(material(current_user.id, assessment.permitted_topic(payload().get("topic"))))


@api.get("/student/profile")
@api.get("/student/progress")
@role("student")
def student():
    return jsonify(profile(current_user.id))


@api.get("/recommendations")
@role("student")
def recommendations():
    return jsonify([dict(topic=topic.id, **recommendation(current_user.id, topic))
                    for topic in topics_for(current_user)])


@api.get("/study-plan")
@role("student")
def plan():
    return jsonify(study_plan(current_user))


@api.get("/statistics")
@role("admin")
def statistics():
    return jsonify({name: db.session.scalar(db.select(db.func.count()).select_from(table))
                    for name, table in [("users", User), ("subjects", Subject), ("topics", Topic),
                                        ("questions", Question), ("attempts", Attempt), ("answers", Answer)]})


@api.get("/model/status")
@login_required
def model_status():
    return jsonify(status())


@api.get("/model/metrics")
@role("admin")
def model_metrics():
    return jsonify(metrics())


@api.post("/language")
@login_required
def language():
    set_language(payload().get("language"))
    return jsonify(language=current_user.locale)
