"""Invariants shared by archival replays and the live endpoint."""
import unittest
from datetime import datetime, timezone, timedelta
import numpy as np

from archive_data import cycles, nbm_rows
from build_panel import unique_values
from network_layout import STATIONS, geometry, tokenize, decode_metar


class NetworkDataTests(unittest.TestCase):
    def test_unseen_airports_never_enter_development_context(self):
        external={s for s,r in STATIONS.items() if r["role"]=="test"}
        for s in STATIONS:
            nodes,xy=geometry(s)
            self.assertEqual(nodes[0],s)
            self.assertFalse(set(nodes[1:]) & external)
            self.assertEqual(len(set(nodes)),5)
            np.testing.assert_array_equal(xy[0],np.zeros(2))

    def test_latest_eligible_report_can_precede_a_late_correction(self):
        issue=1_700_000_000
        old="KORD 011000Z 18010KT 10SM CLR 10/05 A2992"
        late="KORD 011100Z 18010KT 10SM CLR 25/05 A2992"
        reports={"KORD":[(issue-3600,issue-3500,old),(issue-60,issue+1,late)]}
        x,_=tokenize(reports,"KORD",issue)
        self.assertEqual(x[0,-1,0],10)
        self.assertEqual(x[0,-1,-1],60)
        self.assertTrue(np.isnan(x[0,0,0]))
        self.assertTrue(np.isnan(x[1:]).all())

    def test_decode_uses_tenths_and_physical_wind_direction(self):
        obs=decode_metar("KORD 011200Z 27010KT 1 1/2SM BKN025 20/10 A2992 RMK T01980103")
        self.assertEqual(obs[0],19.8)
        self.assertEqual(obs[1],10.3)
        self.assertAlmostEqual(obs[2],18520/3600,places=4)
        self.assertAlmostEqual(obs[3],0,places=4)
        self.assertAlmostEqual(obs[5],1.5*1.609344,places=5)
        self.assertEqual(obs[6],7/8)

    def test_temperature_columns_cross_midnight(self):
        run=datetime(2024,12,31,23,tzinfo=timezone.utc)
        text=b" KORD NBM V4.2 NBH GUIDANCE  12/31/2024 2300 UTC\n UTC  00 01 02 03 04 05 06\n TMP  32 41 32 50 32 32 59"
        rows=nbm_rows(text,run,run+timedelta(hours=1))
        self.assertEqual(rows,[["KORD",5,10,15]])

    def test_schedule_and_conflicting_truth(self):
        times=cycles(2025)
        self.assertEqual(len(set(times)),192)
        self.assertEqual({c.month for c in times},set(range(1,13)))
        self.assertEqual(unique_values([("KORD",1),("KORD",1),("KTPA",2),("KTPA",3)]),{"KORD":(1,)})


if __name__=="__main__":
    unittest.main()
