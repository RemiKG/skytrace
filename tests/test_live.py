"""Integrity and missing-data behavior of the prospective ledger."""

import hashlib
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import live


class LiveLedger(unittest.TestCase):
    def test_issue_and_immutable_writes(self):
        a = datetime(2026, 1, 1, 5, 37, tzinfo=timezone.utc)
        self.assertEqual(live.choose_issue(a), a.replace(hour=6, minute=0))
        self.assertEqual(
            live.choose_issue(a.replace(minute=58)), a.replace(hour=7, minute=0)
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "record.json.gz"
            live.write_json(p, {"temp": 1}, immutable=True)
            original = p.read_bytes()
            with self.assertRaises(FileExistsError):
                live.write_json(p, {"temp": 2}, immutable=True)
            self.assertEqual(p.read_bytes(), original)
            self.assertEqual(live.read_json(p), {"temp": 1})
        self.assertIsNone(live.clean_number(float("nan")))

    def test_intermediate_readings_never_include_target_or_update_predictions(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(live, "LEDGER", Path(tmp) / "ledger"),
        ):
            base = datetime(2026, 1, 2, 6, tzinfo=timezone.utc)
            frozen = {
                "issue": live.iso(base),
                "locked_at": live.iso(base - timedelta(minutes=20)),
                "cases": [
                    {"valid": live.iso(base + timedelta(hours=6)), "model_c": 5.3}
                ],
            }
            now = base + timedelta(hours=7)

            def report(hour, val):
                t = (base + timedelta(hours=hour)).timestamp()
                return [
                    t,
                    t + 60,
                    "METAR KORD 020000Z 00000KT 10SM CLR " + val + "/00 A3000",
                ]

            rows = [report(-1, "00"), report(1, "03"), report(6, "04"), report(7, "05")]
            with (
                patch.object(
                    live, "latest_attested", return_value=[("key", frozen, {})]
                ),
                patch.object(live, "server_now", return_value=now),
                patch.object(live, "metars", return_value=({"KORD": rows}, [])),
            ):
                live.refresh_readings()
            self.assertEqual(frozen["cases"][0]["model_c"], 5.3)
            display = live.history_updates("key")["KORD"]
            self.assertEqual(len(display), 1)
            self.assertEqual(display[0]["temp_c"], 3.0)
            self.assertEqual(display[0]["time"], live.iso(base + timedelta(hours=1)))

    def test_no_local_only_or_late_forecasts_in_feed(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(live, "LEDGER", Path(tmp) / "ledger"),
            patch.object(live, "DOCS", Path(tmp) / "docs"),
            patch.object(
                live,
                "server_now",
                return_value=datetime(2026, 1, 1, tzinfo=timezone.utc),
            ),
        ):
            issue = "2026-01-02T06:00:00Z"
            path = live.LEDGER / "locks" / "key.json.gz"
            case = {"mode": "live", "station": "KORD", "observed_c": None}
            live.write_json(
                path,
                {"issue": issue, "locked_at": "2026-01-02T05:42:00Z", "cases": [case]},
                immutable=True,
            )
            live.make_feed()
            self.assertEqual(live.read_json(live.DOCS / "feed.json")["cases"], [])
            proof = {
                "key": "key",
                "lock_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "github_updated_at": issue,
                "run_url": "https://github.com/example",
            }
            proof_path = live.LEDGER / "proofs" / "key.json"
            live.write_json(proof_path, proof)
            with self.assertRaises(ValueError):
                live.make_feed()
            proof["github_updated_at"] = "2026-01-02T05:44:00Z"
            live.write_json(proof_path, proof)
            live.make_feed()
            c = live.read_json(live.DOCS / "feed.json")["cases"][0]
            self.assertIsNone(c["observed_c"])
            self.assertEqual(c["public_at"], proof["github_updated_at"])
            proof["lock_sha256"] = "bad"
            live.write_json(proof_path, proof)
            with self.assertRaises(ValueError):
                live.make_feed()


if __name__ == "__main__":
    unittest.main()
