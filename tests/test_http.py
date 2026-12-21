import unittest
from fastapi.testclient import TestClient
from api import app

class ForecastService(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)
        self.query={"station":"KORD","issue":"2025-01-01T12:00:00Z","reports":[
            {"station":"KORD","observed_at":"2025-01-01T11:51:00Z","received_at":"2025-01-01T11:55:00Z",
             "raw":"METAR KORD 011151Z 20005KT 10SM CLR 03/01 A3002"}]}

    def test_independent_forecast(self):
        response=self.client.post("/v1/forecast",json=self.query)
        self.assertEqual(response.status_code,200,response.text)
        row=response.json()
        self.assertEqual(len(row["obs_c"]),3)
        self.assertTrue(all(t is not None for t in row["obs_c"]))
        self.assertEqual(row["corrected_c"],[None]*3)

    def test_correction_requires_prior_publication(self):
        self.query["guidance"]={"run":"2025-01-01T11:00:00Z","published_at":"2025-01-01T12:10:00Z","temperature_c":[4,6,7]}
        self.assertEqual(self.client.post("/v1/forecast",json=self.query).status_code,422)
        self.query["guidance"]["published_at"]="2025-01-01T11:50:00Z"
        r=self.client.post("/v1/forecast",json=self.query)
        self.assertEqual(r.status_code,200,r.text)
        self.assertTrue(all(0<=p<=1 for p in r.json()["bust_probability"]))

    def test_received_after_issue(self):
        self.query["reports"][0]["received_at"]="2025-01-01T12:02:00Z"
        self.assertEqual(self.client.post("/v1/forecast",json=self.query).status_code,422)

    def test_ambiguous_timestamp(self):
        self.query["issue"]="2025-01-01T12:00:00"
        self.assertEqual(self.client.post("/v1/forecast",json=self.query).status_code,422)
