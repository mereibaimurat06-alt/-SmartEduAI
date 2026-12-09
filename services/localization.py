from flask import session
from flask_babel import get_locale
from flask_login import current_user

from database import Translation
from extensions import db

LANGUAGES = ("kk", "ru", "en")


def locale():
    return session.get("locale") or (current_user.locale if current_user.is_authenticated else "kk")


def translate(entity, entity_id):
    selected = str(get_locale())
    record = db.session.get(Translation, (entity, str(entity_id), selected))
    if record is None:
        record = db.session.get(Translation, (entity, str(entity_id), "kk"))
    if record is None:
        record = db.session.scalar(db.select(Translation).filter_by(
            entity=entity, entity_id=str(entity_id)).order_by(Translation.locale).limit(1))
    return dict(record.content, language=record.locale) if record else {}


def save_translation(entity, entity_id, language, content):
    db.session.merge(Translation(entity=entity, entity_id=entity_id, locale=language, content=content))
