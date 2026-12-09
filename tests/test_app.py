import re
import importlib.util
from io import BytesIO
from pathlib import Path

import pytest
from babel.messages.pofile import read_po
from openpyxl import load_workbook

from app import create_app
from database import Attempt, Question, Topic, User
from extensions import db
from seed import seed_catalog, seed_demo, seed_lessons


@pytest.fixture()
def app(monkeypatch):
    monkeypatch.setenv("DEMO_PASSWORD", "Testing-only-2026")
    application = create_app({"TESTING": True, "SQLALCHEMY_DATABASE_URI": "sqlite://",
                              "SECRET_KEY": "testing-secret", "SESSION_COOKIE_SECURE": False,
                              "DEVELOPMENT": True, "RATELIMIT_ENABLED": False})
    with application.app_context():
        db.create_all()
        seed_catalog()
        seed_lessons()
        seed_demo()
    return application


@pytest.fixture()
def client(app):
    return app.test_client()


def csrf(client):
    page = client.get("/").data
    return re.search(rb'name="csrf-token" content="([^"]+)"', page)[1].decode()


def login(client, role="student"):
    return client.post("/login", data={"email": f"{role}@smartedu.test", "password": "Testing-only-2026",
                                       "csrf_token": csrf(client)})


def post(client, url, body):
    return client.post(url, json=body, headers={"X-CSRFToken": csrf(client)})


def test_public_pages(client):
    for path in ("/", "/subjects?grade=1", "/subjects?grade=5", "/subjects?grade=11", "/help", "/privacy", "/login", "/register", "/health", "/static/classroom.webp"):
        response = client.get(path)
        assert response.status_code == 200, path
    assert "Математика" in client.get("/subjects?grade=1").get_data(as_text=True)
    assert "Геометрия" in client.get("/subjects?grade=11").get_data(as_text=True)


def test_registration_ignores_privileged_role(app, client):
    response = client.post("/register", data=dict(csrf_token=csrf(client), name="Оқушы Тест",
        email="new@example.com", password="long-password", confirmation="long-password",
        grade="3", role="admin", locale="ru", school_language="kk"))
    assert response.status_code == 303
    with app.app_context():
        student = db.session.scalar(db.select(User).filter_by(email="new@example.com"))
        assert student.role == "student"
        assert student.grade == 3
        assert student.password_hash != "long-password"
    assert client.get("/admin").status_code == 403
    assert client.get("/lessons/fractions").status_code == 404
    assert client.post("/logout", data={"csrf_token": csrf(client)}).status_code == 303
    assert client.get("/api/student/profile").status_code == 401


def test_student_views_and_reports(client):
    assert login(client).status_code == 303
    for path in ("/dashboard", "/subjects", "/lessons/fractions", "/plan", "/results", "/favorites", "/profile"):
        assert client.get(path).status_code == 200, path
    assert client.get("/reports/plan.pdf").data.startswith(b"%PDF")
    assert client.get("/reports/lesson.pdf?topic=fractions").data.startswith(b"%PDF")
    assert post(client, "/api/predict", {"topic": "fractions"}).json["method"] == "rules"
    assert post(client, "/api/predict", {"topic": "unsupported"}).status_code == 404
    assert post(client, "/api/materials/generate", {"topic": "fractions"}).json["title"]
    assert len(client.get("/api/study-plan").json) == 2
    assert client.get("/reports/model-skills/mathematics.csv").status_code == 403


def test_admin_skill_metrics_and_csv(client):
    from ml.predict import skill_report

    if not skill_report("mathematics"):
        pytest.skip("No skill evaluation for the active model.")
    assert login(client, "admin").status_code == 303
    response = client.get("/api/model/metrics")
    result = response.json["mathematics"]
    assert result["topics"]["fractions"]["skill"] == "assistments:280"
    assert result["topics"]["fractions"]["test_actions"] > 0
    csv = client.get("/reports/model-skills/mathematics.csv")
    assert csv.status_code == 200 and b"test_actions" in csv.data
    assert client.get("/admin").status_code == 200


def test_real_model_personalizes_completed_fraction_diagnostics(app, client):
    from ml.feature_mapping import verified_skills
    from ml.predict import bundle

    if not importlib.util.find_spec("tensorflow"):
        pytest.skip("TensorFlow is installed in the ML environment.")
    _, metadata = bundle("mathematics")
    if verified_skills("mathematics", metadata).get("fractions") != "assistments:280":
        pytest.skip("Installed model does not have the attested fractions skill.")

    def complete(client, good):
        topic = {"topic": "fractions"}
        attempt = post(client, "/api/tests/start", dict(topic, kind="diagnostic", count=3)).json["id"]
        questions = client.get(f"/api/questions?attempt={attempt}").json
        for position, record in enumerate(questions, 1):
            with app.app_context():
                expected = db.session.get(Question, record["id"]).correct
            wrong = next((option for option in record["options"] if option != expected), "999")
            answer = expected if good else wrong
            assert post(client, "/api/tests/answer", dict(attempt=attempt, position=position,
                                                           answer=answer)).status_code == 200
        assert post(client, "/api/predict", topic).json["method"] == "rules"
        assert post(client, "/api/diagnostic/submit", {"attempt": attempt}).json["correct"] == (3 if good else 0)
        result = post(client, "/api/materials/generate", topic).json
        assert result["method"] == "lstm"
        adaptive = post(client, "/api/tests/start", dict(topic, kind="adaptive", count=3)).json["id"]
        difficulty = client.get(f"/api/questions?attempt={adaptive}").json[0]["difficulty"]
        assert difficulty == result["level"]
        return result

    login(client)
    support = complete(client, False)
    other = app.test_client()
    assert other.post("/register", data=dict(csrf_token=csrf(other), name="Second learner",
        email="second@example.com", password="different-password", confirmation="different-password",
        grade="5", locale="kk", school_language="kk")).status_code == 303
    extension = complete(other, True)
    assert support["probability"] < extension["probability"]
    assert support["level"] != extension["level"]
    assert support["explanation"] != extension["explanation"]
    assert support["examples"] != extension["examples"]
    assert support["exercises"] != extension["exercises"]
    assert post(other, "/api/predict", {"topic": "present-simple"}).json["method"] == "rules"


def test_diagnostic_language_persistence_and_marking(app, client):
    login(client)
    test = post(client, "/api/tests/start", {"topic": "fractions", "kind": "diagnostic", "count": 3})
    assert test.status_code == 201
    attempt_id = test.json["id"]
    assert client.get(f"/tests/{attempt_id}").status_code == 200
    assert client.get(f"/api/tests/{attempt_id}/results").status_code == 409
    questions = client.get(f"/api/questions?attempt={attempt_id}").json
    with app.app_context():
        expected = [db.session.get(Question, question["id"]).correct for question in questions]
    for index, answer in enumerate(expected, 1):
        assert post(client, "/api/tests/answer", dict(attempt=attempt_id, position=index, answer=answer)).json["saved"]
    assert client.get("/api/student/profile").json["accuracy"] is None
    response = client.post("/language", data={"csrf_token": csrf(client), "language": "ru",
                                             "return_to": f"/tests/{attempt_id}?q=2"})
    assert response.location.endswith("?q=2")
    after = client.get(f"/api/questions?attempt={attempt_id}").json
    assert [row["id"] for row in after] == [row["id"] for row in questions]
    assert [row["answer"] for row in after] == expected
    assert after[0]["language"] == "ru"
    assert "Результаты обучения" in client.get("/results").get_data(as_text=True)
    assert post(client, "/api/language", {"language": "en"}).json["language"] == "en"
    assert "Learning results" in client.get("/results").get_data(as_text=True)
    result = post(client, "/api/diagnostic/submit", {"attempt": attempt_id}).json
    assert result["correct"] == 3
    assert client.get(f"/tests/{attempt_id}/results").status_code == 200
    assert client.get("/api/student/profile").json["accuracy"] == 1


def test_adaptive_selection_and_attempt_ownership(app, client):
    login(client)
    attempt_id = post(client, "/api/tests/start", {"topic": "fractions", "kind": "adaptive"}).json["id"]
    seen = set()
    for position in range(1, 7):
        question = client.get(f"/api/questions?attempt={attempt_id}").json[-1]
        assert question["id"] not in seen
        seen.add(question["id"])
        with app.app_context():
            correct = db.session.get(Question, question["id"]).correct
        assert post(client, "/api/tests/answer", dict(attempt=attempt_id, position=position, answer=correct)).status_code == 200
    assert client.get(f"/api/questions?attempt={attempt_id}").json[-1]["difficulty"] == 3
    assert post(client, "/api/tests/answer", dict(attempt=attempt_id, position=1, answer="0")).status_code == 409
    with app.app_context():
        other = User(name="Other", email="other@example.com", grade=5)
        other.set_password("another-school-password")
        db.session.add(other)
        db.session.commit()
    other_client = app.test_client()
    other_client.post("/login", data={"email": "other@example.com", "password": "another-school-password",
                                     "csrf_token": csrf(other_client)})
    assert other_client.get(f"/api/questions?attempt={attempt_id}").status_code == 404


def test_teacher_assignment_report_and_admin(app, client):
    login(client, "teacher")
    assert client.get("/teacher").status_code == 200
    assert client.get("/teacher/students/999").status_code == 404
    assert client.get("/admin").status_code == 403
    assert client.get("/teacher/topics/fractions/questions").status_code == 200
    assert client.get("/teacher/topics/fractions/material").status_code == 200
    response = client.post("/teacher/assign", data=dict(csrf_token=csrf(client), class_id=1,
                                                         topic="fractions", title="Practice fractions"))
    assert response.status_code == 303
    response = client.get("/reports/class/1.xlsx")
    assert load_workbook(BytesIO(response.data)).active.max_row == 2
    student = app.test_client()
    login(student)
    assert "Practice fractions" in student.get("/dashboard").get_data(as_text=True)
    response = post(student, "/api/tests/start", {"topic": "fractions", "kind": "assigned", "assignment": 1})
    assert response.status_code == 201
    admin = app.test_client()
    login(admin, "admin")
    assert admin.get("/admin").status_code == 200
    assert load_workbook(BytesIO(admin.get("/reports/system.xlsx").data)).active.max_row >= 3
    assert admin.get("/api/statistics").json["questions"] == 60


def test_additional_interactive_formats(app, client):
    from services.assessment import grade

    with app.app_context():
        multiple = db.session.get(Question, "fractions-1-10")
        match = db.session.get(Question, "fractions-2-10")
        order = db.session.get(Question, "present-simple-3-10")
        assert grade(multiple, list(reversed(multiple.correct)))
        assert not grade(multiple, ["a"])
        assert grade(match, match.correct)
        assert grade(order, order.correct)
        assert not grade(order, list(reversed(order.correct)))


def test_validation_and_csrf(client):
    assert client.post("/login", data={"email":"student@smartedu.test"}).status_code == 400
    login(client)
    assert post(client, "/api/tests/start", {"topic": "fractions", "kind": [], "count": 3}).status_code == 400
    assert post(client, "/api/language", {"language": "de"}).status_code == 400
    assert post(client, "/api/tests/start", {"topic": "fractions", "kind": "adaptive", "count": 200}).status_code == 400


def test_local_password_reset_invalidates_existing_session(app, client):
    assert login(client).status_code == 303
    assert client.get("/api/student/profile").status_code == 200
    result = app.test_cli_runner().invoke(args=["reset-password", "student@smartedu.test",
                                                 "--password", "replacement-password"])
    assert result.exit_code == 0, result.output
    assert client.get("/api/student/profile").status_code == 401
    response = client.post("/login", data={"email": "student@smartedu.test", "password": "replacement-password",
                                           "csrf_token": csrf(client)})
    assert response.status_code == 303


def test_seed_idempotent(app):
    with app.app_context():
        seed_catalog()
        seed_lessons()
        seed_demo()
        assert db.session.scalar(db.select(db.func.count()).select_from(Question)) == 60
        assert db.session.scalar(db.select(db.func.count()).select_from(Topic)) == 2


def test_translation_catalog_covers_interface_messages():
    root = Path(__file__).resolve().parents[1]
    sources = [*root.joinpath("templates").glob("*.html"), root / "routes.py"]
    pattern = re.compile(r"""\b_\((['"])(.+?)\1\)""")
    messages = {message for path in sources for _, message in pattern.findall(path.read_text(encoding="utf-8"))}
    for locale in ("kk", "ru", "en"):
        path = root / "translations" / locale / "LC_MESSAGES" / "messages.po"
        with path.open("rb") as stream:
            translated = {entry.id for entry in read_po(stream) if entry.string}
        assert not messages - translated, locale


def test_published_model_metrics_and_legacy_fallback(tmp_path, monkeypatch):
    import json
    import ml.predict as inference

    monkeypatch.setattr(inference, "ROOT", tmp_path)
    legacy = tmp_path / "models" / "mathematics"
    legacy.mkdir(parents=True)
    (legacy / "dkt.keras").touch()
    (legacy / "metadata.json").write_text('{"subject":"mathematics","schema":1}', encoding="utf-8")
    live = tmp_path / "reports" / "kt_v2" / "mathematics"
    live.mkdir(parents=True)
    assert inference.bundle("mathematics")[0] == legacy
    (live / "dkt.keras").touch()
    (live / "metadata.json").write_text(json.dumps({
        "schema": 2, "subject": "mathematics", "architecture": "expanded_lstm"
    }), encoding="utf-8")
    assert inference.bundle("mathematics")[0] == legacy
    report = {"selected_model": "expanded_lstm", "models": {"expanded_lstm": {"accuracy": .75}}}
    (live / "metrics.json").write_text(json.dumps(report), encoding="utf-8")
    assert inference.bundle("mathematics")[0] == live
    assert inference.metrics()["mathematics"] == report
