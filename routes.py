import re
from datetime import date
from functools import wraps

from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, session, url_for
from flask_babel import gettext as _
from flask_login import current_user, login_required, login_user, logout_user
from sqlalchemy.exc import IntegrityError

from database import (Answer, Assignment, Attempt, AuditLog, Classroom, Enrollment, Question,
                      StudyItem, Subject, Topic, User, now)
from extensions import db, limiter
from services import assessment
from services.adaptive_learning import material, profile, study_plan, subjects_for, topics_for
from services.localization import LANGUAGES, save_translation, translate
from services.reports import pdf, spreadsheet

web = Blueprint("web", __name__)


def role(*allowed):
    def decorator(function):
        @login_required
        @wraps(function)
        def guarded(*args, **kwargs):
            if current_user.role not in allowed:
                abort(403)
            return function(*args, **kwargs)
        return guarded
    return decorator


def audit(action):
    db.session.add(AuditLog(user_id=current_user.id, action=action))


def set_language(language):
    if language not in LANGUAGES:
        abort(400)
    session["locale"] = language
    if current_user.is_authenticated:
        current_user.locale = language
        db.session.commit()


@web.get("/")
def home():
    return render_template("home.html")


@web.post("/language")
def language():
    set_language(request.form.get("language"))
    target = request.form.get("return_to", "/")
    if not target.startswith("/") or target.startswith("//") or "\\" in target or any(ord(c) < 32 for c in target):
        target = "/"
    return redirect(target, code=303)


def create_user(form, user_role="student"):
    name, email = form.get("name", "").strip(), form.get("email", "").strip().lower()
    password, confirmation = form.get("password", ""), form.get("confirmation", "")
    locale, school = form.get("locale", "kk"), form.get("school_language", "kk")
    track = form.get("track", "general")
    grade = form.get("grade", type=int) if user_role == "student" else None
    if (not 2 <= len(name) <= 100 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email)
            or len(email) > 254 or not 10 <= len(password) <= 128 or password != confirmation
            or locale not in LANGUAGES or school not in {"kk", "ru"}
            or track not in {"general", "stem", "humanities"}
            or (user_role == "student" and grade not in range(1, 12))):
        return None
    user = User(name=name, email=email, grade=grade, locale=locale, school_language=school,
                role=user_role, track=track)
    user.set_password(password)
    db.session.add(user)
    try:
        if user_role == "student" and grade == 5 and current_app.config["HOSTED_CLASS_ENROLLMENT"]:
            group = db.session.scalar(
                db.select(Classroom).join(User, Classroom.teacher_id == User.id).where(
                    User.email == "teacher@smartedu.test", User.role == "teacher",
                    Classroom.grade == grade, Classroom.name == "5А",
                )
            )
            if group is not None:
                db.session.flush()
                db.session.add(Enrollment(class_id=group.id, student_id=user.id))
        db.session.commit()
    except IntegrityError:
        db.session.rollback()
        return None
    return user


@web.route("/register", methods=["GET", "POST"])
@limiter.limit("10 per minute", methods=["POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("web.dashboard"))
    if request.method == "POST":
        user = create_user(request.form)
        if user:
            session.clear()
            login_user(user)
            return redirect(url_for("web.dashboard"), code=303)
        flash(_("Check the form fields or use a different email address."), "error")
    return render_template("auth.html", registration=True)


@web.route("/login", methods=["GET", "POST"])
@limiter.limit("10 per minute", methods=["POST"])
def sign_in():
    if current_user.is_authenticated:
        return redirect(url_for("web.dashboard"))
    if request.method == "POST":
        email, password = request.form.get("email", "").strip().lower(), request.form.get("password", "")
        user = db.session.scalar(db.select(User).filter_by(email=email)) if len(email) <= 254 else None
        if user and len(password) <= 128 and user.valid_password(password):
            session.clear()
            login_user(user, remember=bool(request.form.get("remember")))
            return redirect(url_for("web.dashboard"), code=303)
        flash(_("Email or password is incorrect."), "error")
    return render_template("auth.html", registration=False)


@web.post("/logout")
@login_required
def sign_out():
    logout_user()
    return redirect(url_for("web.home"), code=303)


@web.get("/dashboard")
@login_required
def dashboard():
    if current_user.role == "teacher":
        return redirect(url_for("web.teacher"))
    if current_user.role == "admin":
        return redirect(url_for("web.admin"))
    attempts = db.session.scalars(db.select(Attempt).filter_by(student_id=current_user.id)
                                  .order_by(Attempt.id.desc()).limit(6)).all()
    assignments = db.session.scalars(db.select(Assignment).join(
        Enrollment, Enrollment.class_id == Assignment.class_id).where(
        Enrollment.student_id == current_user.id)).all()
    return render_template("dashboard.html", progress=profile(current_user.id), attempts=attempts,
                           plan=study_plan(current_user), assignments=assignments)


@web.get("/subjects")
def subjects():
    student = current_user.is_authenticated and current_user.role == "student"
    grade = current_user.grade if student else request.args.get("grade", 5, type=int)
    catalog = subjects_for(current_user) if student else db.session.scalars(
        db.select(Subject).order_by(Subject.id)).all()
    available = db.session.scalars(db.select(Topic).filter_by(grade=grade)).all()
    if student:
        completed = {key for key in db.session.scalars(db.select(StudyItem.topic_id).where(
            StudyItem.student_id == current_user.id, StudyItem.completed_at.is_not(None)))}
    else:
        from database import GradeSubject
        ids = set(db.session.scalars(db.select(GradeSubject.subject_id).where(
            GradeSubject.grade == grade, GradeSubject.language.in_(("*", request.args.get("school", "kk"))))))
        catalog = [subject for subject in catalog if subject.id in ids]
        completed = set()
    return render_template("subjects.html", subjects=catalog, available=available, grade=grade, completed=completed)


@web.get("/lessons/<topic_id>")
@role("student")
def lesson(topic_id):
    topic = assessment.permitted_topic(topic_id)
    item = db.session.get(StudyItem, (current_user.id, topic.id))
    return render_template("lesson.html", topic=topic, content=material(current_user.id, topic),
                           item=item, topics=topics_for(current_user))


@web.post("/lessons/<topic_id>/state")
@role("student")
def lesson_state(topic_id):
    topic = assessment.permitted_topic(topic_id)
    item = db.session.get(StudyItem, (current_user.id, topic.id))
    if not item:
        item = StudyItem(student_id=current_user.id, topic_id=topic.id)
        db.session.add(item)
    action = request.form.get("action")
    if action == "complete":
        item.completed_at = now()
    elif action == "favorite":
        item.favorite = not item.favorite
    elif action == "schedule":
        try:
            item.scheduled = date.fromisoformat(request.form.get("date", ""))
        except ValueError:
            abort(400)
    else:
        abort(400)
    db.session.commit()
    return redirect(url_for("web.lesson", topic_id=topic.id), code=303)


@web.get("/plan")
@role("student")
def plan():
    return render_template("plan.html", plan=study_plan(current_user))


@web.get("/favorites")
@role("student")
def favorites():
    ids = db.session.scalars(db.select(StudyItem.topic_id).filter_by(
        student_id=current_user.id, favorite=True)).all()
    return render_template("favorites.html", topics=[topic for topic in topics_for(current_user) if topic.id in ids])


@web.get("/results")
@role("student")
def progress():
    return render_template("progress.html", progress=profile(current_user.id))


@web.get("/profile")
@login_required
def account():
    return render_template("profile.html")


@web.post("/profile/deletion")
@login_required
def deletion():
    audit("deletion_requested")
    db.session.commit()
    flash(_("Your deletion request was recorded."), "success")
    return redirect(url_for("web.account"), code=303)


@web.post("/tests/start")
@role("student")
def start_test():
    attempt = assessment.start(request.form.get("topic"), request.form.get("kind"),
                               request.form.get("assignment", type=int))
    return redirect(url_for("web.take_test", attempt_id=attempt.id), code=303)


@web.get("/tests/<int:attempt_id>")
@role("student")
def take_test(attempt_id):
    attempt = assessment.owned_attempt(attempt_id)
    if attempt.finished_at:
        return redirect(url_for("web.results", attempt_id=attempt.id))
    position = request.args.get("q", len(attempt.items) if attempt.kind == "adaptive" else 1, type=int)
    if not 1 <= position <= len(attempt.items):
        abort(404)
    item = attempt.items[position - 1]
    if item.shown_at is None:
        item.shown_at = now()
        db.session.commit()
    return render_template("test.html", attempt=attempt, item=item,
                           question=assessment.public_question(item))


def form_answer(kind):
    if kind == "multiple":
        return request.form.getlist("answer")
    if kind == "order":
        return request.form.get("answer", "").split()
    if kind == "match":
        return {key[5:]: value for key, value in request.form.items() if key.startswith("pair_")}
    return request.form.get("answer", "")


@web.post("/tests/<int:attempt_id>/answer")
@role("student")
def answer_test(attempt_id):
    attempt = assessment.owned_attempt(attempt_id)
    position = request.form.get("position", type=int)
    if position is None or not 1 <= position <= len(attempt.items):
        abort(400)
    assessment.save(attempt, position, form_answer(attempt.items[position - 1].question.kind))
    next_position = position if attempt.kind == "review" else min(position + 1, len(attempt.items))
    return redirect(url_for("web.take_test", attempt_id=attempt.id, q=next_position), code=303)


@web.post("/tests/<int:attempt_id>/finish")
@role("student")
def finish_test(attempt_id):
    attempt = assessment.finish(assessment.owned_attempt(attempt_id))
    return redirect(url_for("web.results", attempt_id=attempt.id), code=303)


@web.get("/tests/<int:attempt_id>/results")
@role("student")
def results(attempt_id):
    attempt = assessment.owned_attempt(attempt_id)
    if not attempt.finished_at:
        abort(409)
    return render_template("results.html", attempt=attempt, result=assessment.summary(attempt))


def teacher_groups():
    return db.session.scalars(db.select(Classroom).filter_by(teacher_id=current_user.id)).all()


def teacher_student(student_id):
    groups = [group.id for group in teacher_groups()]
    record = db.session.scalar(db.select(Enrollment).where(
        Enrollment.student_id == student_id, Enrollment.class_id.in_(groups)))
    if not record:
        abort(404)
    return record.student


@web.get("/teacher")
@role("teacher")
def teacher():
    groups = teacher_groups()
    roster = [(group, db.session.scalars(db.select(Enrollment).filter_by(class_id=group.id)).all())
              for group in groups]
    grades = {group.grade for group in groups}
    topics = db.session.scalars(db.select(Topic).where(Topic.grade.in_(grades))).all()
    return render_template("teacher.html", roster=roster, topics=topics)


@web.get("/teacher/students/<int:student_id>")
@role("teacher")
def student_report(student_id):
    student = teacher_student(student_id)
    attempts = db.session.scalars(db.select(Attempt).filter_by(student_id=student.id)
                                  .where(Attempt.finished_at.is_not(None))).all()
    return render_template("progress.html", student=student, progress=profile(student.id), attempts=attempts)


@web.post("/teacher/assign")
@role("teacher")
def assign():
    group_id = request.form.get("class_id", type=int)
    group = next((item for item in teacher_groups() if item.id == group_id), None)
    topic_id = request.form.get("topic")
    topic = db.session.get(Topic, topic_id) if topic_id else None
    title = request.form.get("title", "").strip()
    if not group or not topic or topic.grade != group.grade or not 1 <= len(title) <= 120:
        abort(400)
    question_ids = request.form.getlist("question_ids")
    if not question_ids:
        question_ids = list(db.session.scalars(db.select(Question.id).filter_by(
            topic_id=topic.id).order_by(Question.difficulty, Question.id).limit(9)))
    valid_ids = set(db.session.scalars(db.select(Question.id).filter_by(topic_id=topic.id)))
    if not question_ids or len(question_ids) > 30 or set(question_ids) - valid_ids or len(set(question_ids)) != len(question_ids):
        abort(400)
    try:
        due = date.fromisoformat(request.form["due"]) if request.form.get("due") else None
    except ValueError:
        abort(400)
    db.session.add(Assignment(class_id=group.id, topic_id=topic.id, title=title,
                              question_ids=question_ids, due=due))
    audit("assignment_created")
    db.session.commit()
    flash(_("Assignment saved."), "success")
    return redirect(url_for("web.teacher"), code=303)


@web.route("/teacher/topics/<topic_id>/questions", methods=["GET", "POST"])
@role("teacher", "admin")
def question_editor(topic_id):
    topic = db.get_or_404(Topic, topic_id)
    if current_user.role == "teacher" and topic.grade not in {group.grade for group in teacher_groups()}:
        abort(403)
    if request.method == "POST":
        from uuid import uuid4
        key = uuid4().hex
        prompt = request.form.get("prompt", "").strip()
        correct = request.form.get("correct", "").strip()
        incorrect = request.form.get("incorrect", "").strip()
        kind = request.form.get("kind")
        difficulty = request.form.get("difficulty", type=int)
        language = request.form.get("locale")
        if (not 1 <= len(prompt) <= 2000 or difficulty not in (1, 2, 3) or
                language not in LANGUAGES or kind not in {"single", "numeric", "open", "code", "fill", "analysis"} or
                (kind == "single" and (not correct or not incorrect or correct == incorrect)) or
                (kind in {"numeric", "fill"} and not correct)):
            abort(400)
        if kind == "numeric":
            from fractions import Fraction
            try:
                Fraction(correct)
            except (ValueError, ZeroDivisionError):
                abort(400)
        expected = "0" if kind == "single" else [correct] if kind == "fill" else correct
        db.session.add(Question(id=key, topic_id=topic.id, difficulty=difficulty,
                                kind=kind, correct=expected, source="SmartEdu teacher"))
        content = {"prompt": prompt, "explanation": request.form.get("explanation", "")[:2000],
                   "options": {"0": correct, "1": incorrect} if kind == "single" else {}}
        save_translation("question", key, language, content)
        audit("question_created")
        db.session.commit()
        return redirect(url_for("web.question_editor", topic_id=topic.id), code=303)
    questions = db.session.scalars(db.select(Question).filter_by(topic_id=topic.id)).all()
    groups = [group for group in teacher_groups() if group.grade == topic.grade] if current_user.role == "teacher" else []
    return render_template("questions.html", topic=topic, questions=questions, groups=groups)


@web.route("/teacher/topics/<topic_id>/material", methods=["GET", "POST"])
@role("teacher", "admin")
def edit_material(topic_id):
    topic = db.get_or_404(Topic, topic_id)
    if current_user.role == "teacher" and topic.grade not in {group.grade for group in teacher_groups()}:
        abort(403)
    from flask_babel import get_locale
    from database import Translation

    language = request.values.get("locale", str(get_locale()))
    if language not in LANGUAGES:
        abort(400)
    if request.method == "POST":
        title = request.form.get("title", "").strip()
        objective = request.form.get("objective", "").strip()
        theory = [request.form.get(f"level_{level}", "").strip() for level in range(1, 4)]
        if not 1 <= len(title) <= 120 or not 1 <= len(objective) <= 600 or any(
            not 1 <= len(block) <= 4000 for block in theory
        ):
            abort(400)
        save_translation("topic", topic.id, language, dict(title=title, objective=objective, theory=theory))
        audit("material_edited")
        db.session.commit()
        return redirect(url_for("web.edit_material", topic_id=topic.id, locale=language), code=303)
    record = db.session.get(Translation, ("topic", topic.id, language))
    return render_template("edit_material.html", topic=topic, language=language, content=record.content if record else {})


@web.post("/teacher/answers/<int:answer_id>/review")
@role("teacher")
def review(answer_id):
    answer = db.get_or_404(Answer, answer_id)
    attempt = db.session.get(Attempt, answer.attempt_id)
    teacher_student(attempt.student_id)
    if not attempt.finished_at or not answer.answered_at or answer.question.kind not in assessment.MANUAL:
        abort(409)
    result = request.form.get("correct")
    if result not in ("yes", "no"):
        abort(400)
    answer.correct = result == "yes"
    answer.feedback = request.form.get("feedback", "")[:2000]
    audit("answer_reviewed")
    db.session.commit()
    return redirect(url_for("web.student_report", student_id=attempt.student_id), code=303)


@web.route("/admin", methods=["GET", "POST"])
@role("admin")
def admin():
    if request.method == "POST":
        operation = request.form.get("operation")
        if operation == "teacher":
            if not create_user(request.form, "teacher"):
                abort(400)
        elif operation == "class":
            teacher_id = request.form.get("teacher_id", type=int)
            teacher_user = db.session.get(User, teacher_id) if teacher_id else None
            grade, name = request.form.get("grade", type=int), request.form.get("name", "").strip()
            if not teacher_user or teacher_user.role != "teacher" or grade not in range(1, 12) or not 1 <= len(name) <= 100:
                abort(400)
            db.session.add(Classroom(teacher_id=teacher_id, grade=grade, name=name))
        elif operation == "enroll":
            group_id, student_id = request.form.get("group_id", type=int), request.form.get("student_id", type=int)
            group = db.session.get(Classroom, group_id) if group_id else None
            student = db.session.get(User, student_id) if student_id else None
            if not group or not student or student.role != "student" or group.grade != student.grade:
                abort(400)
            db.session.merge(Enrollment(class_id=group.id, student_id=student.id))
        else:
            abort(400)
        audit(f"admin_{operation}")
        db.session.commit()
        return redirect(url_for("web.admin"), code=303)
    from ml.predict import metrics, status
    return render_template("admin.html", users=db.session.scalars(db.select(User)).all(),
                           groups=db.session.scalars(db.select(Classroom)).all(), status=status(), metrics=metrics(),
                           logs=db.session.scalars(db.select(AuditLog).order_by(AuditLog.id.desc()).limit(20)).all())


@web.get("/reports/system.xlsx")
@role("admin")
def download_system():
    from ml.predict import metrics

    rows = [[_("Subject"), _("Grade"), _("Topic"), _("Questions")]]
    for topic in db.session.scalars(db.select(Topic).order_by(Topic.grade, Topic.id)):
        question_count = db.session.scalar(db.select(db.func.count()).select_from(Question).filter_by(topic_id=topic.id))
        rows.append([translate("subject", topic.subject_id)["title"], topic.grade,
                     translate("topic", topic.id)["title"], question_count])
    rows.extend([[], [_("Model status"), "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Log Loss", "Brier"]])
    for subject, report in metrics().items():
        result = report.get("models", {}).get(report.get("selected_model", "lstm"))
        if result:
            rows.append([translate("subject", subject)["title"]] + [result.get(metric) for metric in
                        ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss", "brier")])
    return spreadsheet(rows, "smartedu-system.xlsx")


@web.get("/reports/model-skills/<subject>.csv")
@role("admin")
def download_model_skills(subject):
    from flask import send_file
    from ml.predict import skill_report, skill_report_path

    if not skill_report(subject):
        abort(404)
    path = skill_report_path(subject).with_suffix(".csv")
    if not path.is_file():
        abort(404)
    return send_file(path, as_attachment=True, download_name=f"{subject}-skills.csv")


@web.get("/reports/<kind>.pdf")
@role("student", "teacher")
def download_pdf(kind):
    if current_user.role == "teacher":
        if kind != "student":
            abort(404)
        student_id = request.args.get("student", type=int)
        student = teacher_student(student_id)
    else:
        student = current_user
    if kind == "plan":
        title = _("Study plan")
        lines = [f"{row['date']}  {row['title']}  ({row['minutes']} min)" for row in study_plan(student)]
    elif kind == "lesson":
        title = _("Lesson")
        content = material(student.id, assessment.permitted_topic(request.args.get("topic")))
        lines = [content["title"], content["objective"], content["explanation"]]
    elif kind in {"progress", "student"}:
        title = _("Learning results")
        result = profile(student.id)
        lines = [student.name, f"{_('Correct answers')} / {_('Answers')}: {result['correct']} / {result['attempted']}"]
    else:
        abort(404)
    return pdf(title, lines, f"{kind}.pdf")


@web.get("/reports/class/<int:group_id>.xlsx")
@role("teacher")
def download_class(group_id):
    if group_id not in {group.id for group in teacher_groups()}:
        abort(404)
    rows = [[_("Name"), _("Answers"), _("Correct answers"), _("Accuracy")]]
    for record in db.session.scalars(db.select(Enrollment).filter_by(class_id=group_id)):
        result = profile(record.student_id)
        rows.append([record.student.name, result["attempted"], result["correct"], result["accuracy"]])
    return spreadsheet(rows, "class.xlsx", (4,))


@web.get("/<page>")
def info(page):
    if page not in {"about", "help", "privacy", "terms"}:
        abort(404)
    return render_template("info.html", page=page)
