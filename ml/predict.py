import json
import math
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from ml.feature_mapping import verified_skills

ROOT = Path(__file__).resolve().parents[1]
SUBJECTS = {"mathematics", "english"}


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def bundle(subject):
    version = os.getenv("SMARTEDU_KT_VERSION")
    if version not in {"legacy", "v2"}:
        releases = [("kt_v3_release.json", "v3")]
        if version != "v3":
            releases.insert(0, ("kt_full_release.json", "full_colab"))
        for manifest, protocol in releases:
            location = read_json(ROOT / "reports" / manifest).get(subject)
            if isinstance(location, str):
                candidate_path = Path(location)
                candidate = read_json(candidate_path / "metadata.json")
                comparison = read_json(candidate_path / "metrics.json")
                if (candidate.get("subject") == subject and candidate.get("schema") == 2
                        and candidate.get("protocol") == protocol
                        and candidate.get("architecture") == comparison.get("selected_model")
                        and (candidate_path / "dkt.keras").is_file()):
                    return candidate_path, candidate
    improved = ROOT / "reports" / "kt_v2" / subject
    candidate = read_json(improved / "metadata.json")
    comparison = read_json(improved / "metrics.json")
    if (version != "legacy"
            and candidate.get("subject") == subject and candidate.get("schema") == 2
            and candidate.get("architecture") == comparison.get("selected_model")
            and (improved / "dkt.keras").is_file()):
        return improved, candidate
    path = ROOT / "models" / subject
    metadata = read_json(path / "metadata.json")
    ready = metadata.get("subject") == subject and metadata.get("schema") == 1 and (path / "dkt.keras").is_file()
    return path, metadata if ready else {}


def status():
    subjects = {}
    for subject in sorted(SUBJECTS):
        _, metadata = bundle(subject)
        subjects[subject] = {"trained": bool(metadata), "verified_topics": sorted(
            verified_skills(subject, metadata)), "dataset": metadata.get("dataset"),
            "trained_at": metadata.get("trained_at"), "architecture": metadata.get("architecture")}
    return subjects


def metrics():
    results = {}
    for subject in sorted(SUBJECTS):
        directory, metadata = bundle(subject)
        source = directory if metadata.get("schema") == 2 else ROOT / "reports" / subject
        report = read_json(source / "metrics.json")
        details = skill_report(subject, directory)
        if details:
            report["skills"] = details["skills"]
            index = {row["skill"]: row for row in details["skills"] if row["grouping"] != "tag"}
            report["topics"] = {topic: index[skill] for topic, skill in verified_skills(subject, metadata).items()
                                if skill in index}
        results[subject] = report
    return results


def skill_report_path(subject):
    location = read_json(ROOT / "reports" / "skill_metrics_location.json").get("directory")
    return (Path(location) if location else ROOT / "reports" / "skills") / f"{subject}.json"


def skill_report(subject, directory=None):
    if subject not in SUBJECTS:
        return {}
    directory = directory if directory is not None else bundle(subject)[0]
    artifact = directory / "dkt.keras"
    details = read_json(skill_report_path(subject))
    if (artifact.is_file() and details.get("model_path") == str(artifact.resolve())
            and details.get("model_mtime_ns") == artifact.stat().st_mtime_ns):
        return details
    return {}


@lru_cache(maxsize=4)
def load_model(path, modified_ns):
    from tensorflow.keras.models import load_model as keras_load
    return keras_load(path, compile=False)


def predict_topic(subject, topic, history):
    if subject not in SUBJECTS or not history:
        return None
    directory, metadata = bundle(subject)
    primary = predict_bundle(subject, topic, history, directory, metadata)
    weight = metadata.get("blend_v3_weight")
    if primary is not None and isinstance(weight, (int, float)) and 0 < weight < 1:
        previous = ROOT / "reports" / "kt_v2" / subject
        prior = predict_bundle(subject, topic, history, previous, read_json(previous / "metadata.json"))
        if prior is not None:
            return primary * weight + prior * (1 - weight)
    return primary


def predict_bundle(subject, topic, history, directory, metadata):
    mapping = verified_skills(subject, metadata)
    target = mapping.get(topic)
    skills = metadata.get("skills", {})
    if target not in skills:
        return None
    try:
        from ml.dataset import features

        if metadata["schema"] == 2:
            from ml.kt_features import History

            encoder = History(metadata, metadata["length"])
            for answer in history:
                observed = getattr(answer, "answered_at", None)
                timestamp = observed.replace(tzinfo=timezone.utc).timestamp() if observed else None
                encoder.add({"skill_id": mapping.get(answer.question.topic_id),
                             "is_correct": int(answer.correct), "response_time": answer.seconds,
                             "timestamp": timestamp})
            encoded = encoder.encode({"skill_id": target, "timestamp": datetime.now(timezone.utc).timestamp()})
            if metadata.get("protocol") in {"v3", "full_colab"}:
                sequence, target_features, context = encoded
                visible_length = max(1, min(metadata["length"], len(encoder.sequence)))
                encoded = sequence[:visible_length], target_features, context
            inputs = [array[None, ...] for array in encoded]
        else:
            previous = [(skills.get(mapping.get(answer.question.topic_id), 1), int(answer.correct),
                         answer.seconds) for answer in history]
            inputs = features(previous, skills[target], metadata)[None, ...]
        path = directory / "dkt.keras"
        model = load_model(path, path.stat().st_mtime_ns)
        probability = float(model(inputs, training=False).numpy()[0, 0])
        return probability if math.isfinite(probability) and 0 <= probability <= 1 else None
    except (ImportError, ValueError, TypeError, RuntimeError, OSError, KeyError):
        return None
