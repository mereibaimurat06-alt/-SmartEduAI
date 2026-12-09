from datetime import datetime, timezone
import hashlib

from flask_login import UserMixin
from sqlalchemy import event
from sqlalchemy.engine import Engine
from werkzeug.security import check_password_hash, generate_password_hash

from extensions import db


def now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


@event.listens_for(Engine, "connect")
def enable_sqlite_foreign_keys(connection, _):
    if connection.__class__.__module__ == "sqlite3":
        connection.execute("PRAGMA foreign_keys=ON")


class User(UserMixin, db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(254), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(12), default="student", nullable=False)
    grade = db.Column(db.Integer)
    locale = db.Column(db.String(2), default="kk", nullable=False)
    school_language = db.Column(db.String(2), default="kk", nullable=False)
    track = db.Column(db.String(20), default="general", nullable=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def valid_password(self, password):
        return check_password_hash(self.password_hash, password)

    def get_id(self):
        # Replacing the password invalidates the session and remember-me token.
        version = hashlib.sha256(self.password_hash.encode()).hexdigest()[:24]
        return f"{self.id}:{version}"


class CurriculumSource(db.Model):
    __tablename__ = "curriculum_sources"
    id = db.Column(db.String(24), primary_key=True)
    url = db.Column(db.String(255), nullable=False)
    version = db.Column(db.String(80), nullable=False)
    year = db.Column(db.Integer, nullable=False)


class Subject(db.Model):
    __tablename__ = "subjects"
    id = db.Column(db.String(40), primary_key=True)
    icon = db.Column(db.String(32), nullable=False)
    source_id = db.Column(db.ForeignKey("curriculum_sources.id"), nullable=False)


class GradeSubject(db.Model):
    __tablename__ = "grade_subjects"
    subject_id = db.Column(db.ForeignKey("subjects.id"), primary_key=True)
    grade = db.Column(db.Integer, primary_key=True)
    language = db.Column(db.String(2), primary_key=True, default="*")
    track = db.Column(db.String(20), primary_key=True, default="*")


class Topic(db.Model):
    __tablename__ = "topics"
    id = db.Column(db.String(60), primary_key=True)
    subject_id = db.Column(db.ForeignKey("subjects.id"), nullable=False, index=True)
    grade = db.Column(db.Integer, nullable=False)
    term = db.Column(db.Integer, nullable=False)
    objective_code = db.Column(db.String(30))
    subject = db.relationship(Subject)


class Question(db.Model):
    __tablename__ = "questions"
    id = db.Column(db.String(80), primary_key=True)
    topic_id = db.Column(db.ForeignKey("topics.id"), nullable=False, index=True)
    difficulty = db.Column(db.Integer, nullable=False)
    kind = db.Column(db.String(20), nullable=False)
    correct = db.Column(db.JSON, nullable=False)
    expected_seconds = db.Column(db.Integer, nullable=False, default=45)
    source = db.Column(db.String(255), nullable=False)
    topic = db.relationship(Topic)


class Translation(db.Model):
    __tablename__ = "translations"
    entity = db.Column(db.String(25), primary_key=True)
    entity_id = db.Column(db.String(80), primary_key=True)
    locale = db.Column(db.String(2), primary_key=True)
    content = db.Column(db.JSON, nullable=False)


class Classroom(db.Model):
    __tablename__ = "classes"
    id = db.Column(db.Integer, primary_key=True)
    teacher_id = db.Column(db.ForeignKey("users.id"), nullable=False, index=True)
    name = db.Column(db.String(100), nullable=False)
    grade = db.Column(db.Integer, nullable=False)


class Enrollment(db.Model):
    __tablename__ = "class_students"
    class_id = db.Column(db.ForeignKey("classes.id"), primary_key=True)
    student_id = db.Column(db.ForeignKey("users.id"), primary_key=True)
    student = db.relationship(User)


class Assignment(db.Model):
    __tablename__ = "assignments"
    id = db.Column(db.Integer, primary_key=True)
    class_id = db.Column(db.ForeignKey("classes.id"), nullable=False)
    topic_id = db.Column(db.ForeignKey("topics.id"), nullable=False)
    title = db.Column(db.String(120), nullable=False)
    question_ids = db.Column(db.JSON, nullable=False)
    due = db.Column(db.Date)
    topic = db.relationship(Topic)


class Attempt(db.Model):
    __tablename__ = "test_attempts"
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.ForeignKey("users.id"), nullable=False, index=True)
    topic_id = db.Column(db.ForeignKey("topics.id"), nullable=False)
    assignment_id = db.Column(db.ForeignKey("assignments.id"))
    kind = db.Column(db.String(20), nullable=False)
    limit = db.Column(db.Integer, nullable=False)
    started_at = db.Column(db.DateTime, default=now, nullable=False)
    finished_at = db.Column(db.DateTime)
    topic = db.relationship(Topic)
    items = db.relationship("Answer", order_by="Answer.position", cascade="all, delete-orphan")


class Answer(db.Model):
    __tablename__ = "student_answers"
    __table_args__ = (db.UniqueConstraint("attempt_id", "position"),
                      db.UniqueConstraint("attempt_id", "question_id"))
    id = db.Column(db.Integer, primary_key=True)
    attempt_id = db.Column(db.ForeignKey("test_attempts.id"), nullable=False, index=True)
    position = db.Column(db.Integer, nullable=False)
    question_id = db.Column(db.ForeignKey("questions.id"), nullable=False)
    value = db.Column(db.JSON)
    correct = db.Column(db.Boolean)
    feedback = db.Column(db.Text)
    shown_at = db.Column(db.DateTime)
    answered_at = db.Column(db.DateTime)
    seconds = db.Column(db.Float)
    question = db.relationship(Question)


class StudyItem(db.Model):
    __tablename__ = "study_plan_items"
    student_id = db.Column(db.ForeignKey("users.id"), primary_key=True)
    topic_id = db.Column(db.ForeignKey("topics.id"), primary_key=True)
    scheduled = db.Column(db.Date)
    completed_at = db.Column(db.DateTime)
    favorite = db.Column(db.Boolean, nullable=False, default=False)


class AuditLog(db.Model):
    __tablename__ = "audit_logs"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.ForeignKey("users.id"), nullable=False)
    action = db.Column(db.String(100), nullable=False)
    timestamp = db.Column(db.DateTime, default=now, nullable=False)
