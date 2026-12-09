import json

import pytest

np = pytest.importorskip("numpy")


def test_skill_summary_keeps_unseen_and_single_class_groups():
    pytest.importorskip("sklearn")
    from ml.skill_metrics import groups_for, summarize

    first = groups_for("ednet", "ednet:1;2")
    second = groups_for("ednet", "ednet:2")
    names = {("ednet:3", "tag"): "3"}
    results = {(row["skill"], row["grouping"]): row for row in summarize(
        [first, second], np.array([0, 1]), np.array([.1, .8]), .5, names)}
    assert results["ednet:2", "tag"]["test_actions"] == 2
    assert results["ednet:2", "tag"]["roc_auc"] == 1
    assert results["ednet:1", "tag"]["roc_auc"] is None
    assert results["ednet:3", "tag"]["accuracy"] is None


def test_spread_covers_late_targets_without_current_labels(tmp_path):
    from ml.kt_features import examples

    source = tmp_path / "interactions.jsonl"
    records = [dict(student_id="a", skill_id="skill", question_id="item", timestamp=i, is_correct=i % 2,
                    response_time=3) for i in range(1, 302)]
    source.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    config = dict(dataset="ednet", vocabularies=dict(skill_id={"skill": 2}, question_id={"item": 2},
                  topic_id={}), difficulty=dict(skill_id={}, question_id={}))
    result = list(examples(source, config, 200, lambda _: True, limit_per_student=4, spread=True))
    assert len(result) == 4
    assert np.count_nonzero(result[0][0][0][:, 4]) == 1
    assert np.count_nonzero(result[-1][0][0][:, 4]) == 200
    assert result[-1][0][0][-1, 2] == 1 + records[-2]["is_correct"]
    assert result[-1][1] == records[-1]["is_correct"]


@pytest.mark.parametrize("architecture", ["bilstm_attention", "sakt", "akt"])
def test_attention_predictions_ignore_padding(architecture):
    pytest.importorskip("keras")
    pytest.importorskip("tensorflow")
    from ml.kt_v3_model import build

    config = {"vocabularies": {"skill_id": {"s": 2}, "question_id": {"q": 2}}}
    model = build(config, dict(architecture=architecture, units=32, embedding=12, dropout=.2,
                               length=50, learning_rate=.001))
    prefix = np.array([[[2, 2, 2, .1, 2], [2, 2, 1, .5, 2]]], dtype=np.float32)
    target = np.array([[2, 2, 1]], dtype=np.int32)
    context = np.zeros((1, 17), dtype=np.float32)
    padded = np.pad(prefix, ((0, 0), (0, 6), (0, 0)))
    np.testing.assert_allclose(model([prefix, target, context], training=False),
                               model([padded, target, context], training=False), atol=1e-6)
