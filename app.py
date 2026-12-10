from pathlib import Path
from hmac import compare_digest

import click
from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, url_for
from flask_babel import get_locale
from flask_login import current_user
from werkzeug.exceptions import HTTPException

load_dotenv()

from config import Config
from database import User
from extensions import babel, csrf, db, limiter, login, migrate
from services.localization import locale, translate


def create_app(overrides=None):
    app = Flask(__name__, instance_relative_config=True)
    app.config.from_object(Config)
    if overrides:
        app.config.update(overrides)
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    db.init_app(app)
    login.init_app(app)
    csrf.init_app(app)
    migrate.init_app(app, db)
    babel.init_app(app, locale_selector=locale)
    limiter.init_app(app)

    from routes import web
    from api import api
    app.register_blueprint(web)
    app.register_blueprint(api)

    @login.user_loader
    def user_loader(user_id):
        key, _, version = user_id.partition(":")
        user = db.session.get(User, int(key)) if key.isdecimal() else None
        if user and version and compare_digest(user.get_id(), user_id):
            return user
        return None

    @login.unauthorized_handler
    def unauthorized():
        if request.path.startswith("/api/"):
            return jsonify(error="Unauthorized"), 401
        return redirect(url_for("web.sign_in"))

    @app.errorhandler(HTTPException)
    def error(exception):
        if request.path.startswith("/api/"):
            return jsonify(error=exception.name), exception.code
        return render_template("error.html", code=exception.code, name=exception.name), exception.code

    @app.context_processor
    def globals_for_templates():
        return {"tr": translate, "locale": str(get_locale())}

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        if current_user.is_authenticated or request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.cli.command("seed")
    @click.option("--demo", is_flag=True)
    def seed_command(demo):
        from seed import seed_catalog, seed_demo, seed_lessons
        seed_catalog()
        seed_lessons()
        if demo:
            try:
                seed_demo()
            except ValueError as error:
                raise click.ClickException(str(error)) from error
        click.echo("SmartEdu content loaded.")

    @app.cli.command("reset-password")
    @click.argument("email")
    @click.password_option(confirmation_prompt=True)
    def reset_password(email, password):
        """Set a replacement password from the local administration console."""
        from database import AuditLog

        user = db.session.scalar(db.select(User).filter_by(email=email.strip().lower()))
        if not user:
            raise click.ClickException("Account not found.")
        if not 10 <= len(password) <= 128:
            raise click.ClickException("Use a password of 10 to 128 characters.")
        user.set_password(password)
        db.session.add(AuditLog(user_id=user.id, action="local_password_reset"))
        db.session.commit()
        click.echo("Password updated.")

    @app.cli.command("seed-hosted-teacher")
    @click.option("--password", envvar="SMARTEDU_TEACHER_PASSWORD", required=True, hide_input=True)
    def seed_hosted_teacher(password):
        """Provision the hosted demonstration teacher and its class."""
        from database import Classroom, Enrollment

        if not 16 <= len(password) <= 128:
            raise click.ClickException("Set SMARTEDU_TEACHER_PASSWORD to a 16–128 character secret.")
        email = "teacher@smartedu.test"
        teacher = db.session.scalar(db.select(User).filter_by(email=email))
        if teacher is None:
            teacher = User(email=email, name="SmartEdu Teacher", role="teacher")
            teacher.set_password(password)
            db.session.add(teacher)
            db.session.flush()
        elif teacher.role != "teacher":
            raise click.ClickException("The hosted teacher email belongs to an existing non-teacher account.")
        elif not teacher.valid_password(password):
            teacher.set_password(password)

        group = db.session.scalar(db.select(Classroom).filter_by(teacher_id=teacher.id, name="5А"))
        if group is None:
            group = Classroom(teacher_id=teacher.id, name="5А", grade=5)
            db.session.add(group)
            db.session.flush()
        if app.config["HOSTED_CLASS_ENROLLMENT"] and group.grade == 5:
            assigned = db.select(Enrollment.student_id).where(Enrollment.student_id == User.id).exists()
            students = db.session.scalars(db.select(User.id).where(User.role == "student", User.grade == 5, ~assigned))
            db.session.add_all(Enrollment(class_id=group.id, student_id=student_id) for student_id in students)
        db.session.commit()
        click.echo("Hosted teacher is ready.")

    @app.get("/health")
    def health():
        db.session.execute(db.text("SELECT 1"))
        return jsonify(status="ok")

    return app
