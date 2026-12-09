def interactions(rows, filename, _):
    for row in rows:
        label = row.get("correct", "").lower()
        if label not in {"true", "false", "1", "0"}:
            continue
        exercise = row["exercise"]
        yield (row["user_id"], None, exercise, float(row["time_done"]) / 1e6,
               float(row["time_taken"]) if row.get("time_taken") else None,
               None, None, int(label in ("true", "1")))