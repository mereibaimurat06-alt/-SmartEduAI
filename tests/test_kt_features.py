import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires the ML environment")
class KnowledgeTracingTest(unittest.TestCase):
    def test_target_label_and_current_duration_are_hidden(self):
        import numpy as np
        from ml.kt_features import History

        history = History(self.config(), 50)
        past = dict(skill_id="skill", question_id="item", is_correct=1, response_time=12, timestamp=10)
        history.add(past)
        target = dict(past, timestamp=100)
        changed = dict(target, is_correct=0, response_time=300, user_answer="wrong", correct_answer="right")
        for before, after in zip(history.encode(target), history.encode(changed), strict=True):
            np.testing.assert_array_equal(before, after)

    def test_same_ednet_bundle_answers_do_not_enter_features(self):
        import numpy as np
        from ml.kt_features import examples

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            events = [dict(student_id="u", skill_id="skill", question_id="item", timestamp=timestamp,
                           is_correct=label, response_time=1) for timestamp, label in [(1, 1), (2, 0), (3, 1)]]
            path.write_text("".join(json.dumps(row) + "\n" for row in events), encoding="utf-8")
            sessions = {"u": {(1, "item"): 1, (2, "item"): 1, (3, "item"): 2}}
            second, third = list(examples(path, self.config(), 50, lambda _: True, sessions=sessions))
            self.assertEqual(second[0][2][1], 0)
            self.assertEqual(np.count_nonzero(third[0][0][:, 4]), 2)

    def test_held_out_items_do_not_enter_vocab(self):
        from ml.kt_features import fit_vocabulary

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text('{"student_id":"held-out","question_id":"secret","is_correct":1}\n'
                            '{"student_id":"training","question_id":"visible","is_correct":0}\n',
                            encoding="utf-8")
            config, refs = fit_vocabulary(path, {"held-out"}, "assistments")
            self.assertNotIn("secret", config["vocabularies"]["question_id"])
            self.assertNotIn("held-out", refs)

    @staticmethod
    def config():
        return dict(dataset="ednet", vocabularies=dict(skill_id={"skill": 2}, question_id={"item": 2},
                                                      topic_id={}),
                    difficulty=dict(skill_id={}, question_id={}))