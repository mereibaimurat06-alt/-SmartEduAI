from math import isfinite


def interactions(rows, filename, _):
    for row in rows:
        skill = row.get("skill_id")
        if row.get("correct") not in ("0", "1") or not row.get("user_id"):
            continue
        if row.get("original") not in (None, "", "1"):
            continue
        if not row.get("problem_id"):
            continue
        try:
            order = float(row["order_id"])
        except (KeyError, ValueError, TypeError):
            continue
        if not isfinite(order):
            continue
        try:
            seconds = float(row.get("ms_first_response")) / 1000
        except (ValueError, TypeError):
            seconds = None
        yield (row["user_id"], row["problem_id"], skill, order,
               seconds if seconds is not None and isfinite(seconds) and seconds >= 0 else None,
               row.get("answer_text") or None, None, int(row["correct"]))
