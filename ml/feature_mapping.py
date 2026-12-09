import json
from pathlib import Path

MAPPING_PATH = Path(__file__).resolve().parents[1] / "data" / "curriculum" / "skill_mapping.json"


def verified_skills(subject, metadata, path=MAPPING_PATH):
    """Only use reviewed mappings that occur in the installed model's training vocabulary."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        table = document.get(subject, {})
        return {
            topic: mapping["skill"]
            for topic, mapping in table.items()
            if isinstance(mapping, dict)
            and mapping.get("status") == "verified_content_overlap"
            and mapping.get("dataset") == metadata.get("dataset")
            and mapping.get("skill") in metadata.get("skills", {})
            and mapping.get("evidence")
        }
    except (OSError, ValueError, AttributeError, TypeError):
        return {}
