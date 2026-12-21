import unittest
from discussions import lookup
from api import Query,inputs
from pathlib import Path
import json

class DiscussionClocks(unittest.TestCase):
    def test_post_issue_revision_does_not_replace_original(self):
        versions=[dict(epoch=10000,sha256="old",office="LOT"),dict(epoch=13000,sha256="new",office="LOT")]
        self.assertEqual(lookup(versions,"LOT",12400)["sha256"],"old")

    def test_ambiguous_same_minute_withheld(self):
        rows=[dict(epoch=10000,sha256=k,office="LOT") for k in ["a","b"]]
        self.assertIsNone(lookup(rows,"LOT",12400))

    def test_office_mismatch_rejected_before_encoding(self):
        q=json.loads((Path(__file__).resolve().parents[1]/"examples/ohare.json").read_text())
        q["discussion"]["office"]="SEW"
        with self.assertRaisesRegex(ValueError,"office"):
            inputs(Query.model_validate(q))

    def test_late_discussion_rejected_before_encoding(self):
        q=json.loads((Path(__file__).resolve().parents[1]/"examples/ohare.json").read_text())
        q["discussion"]["received_at"]="2026-12-31T00:00:00Z"
        with self.assertRaisesRegex(ValueError,"clock"):
            inputs(Query.model_validate(q))
