import csv
import io
import json
import unittest

import models as M
from services import police_station_service as PS
from tests import helpers as H


class TestReportsAndStations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = H.get_env(); cls.app = cls.env["app"]
        cls.client = H.register_and_login(cls.app, "reporter")
        tok = H.csrf(cls.client, "/assessment")
        cls.client.post("/assessment", data=H.assessment_form(cls.env, tok), follow_redirects=True)
        cls.client.post("/assessment", data=H.assessment_form(cls.env, tok, time="03:00"), follow_redirects=True)
        db = M.connect(cls.env["db_path"]); cls.uid = M.find_user(db, "reporter")["id"]; cls.ids = [r["id"] for r in M.query_assessments(db, cls.uid)]; db.close()

    def test_pdf_report(self):
        r = self.client.get(f"/reports/pdf/{self.ids[0]}")
        self.assertEqual(r.status_code, 200); self.assertEqual(r.mimetype, "application/pdf"); self.assertTrue(r.data.startswith(b"%PDF")); self.assertGreater(len(r.data), 20000)

    def test_json_report_matches_database(self):
        j = json.loads(self.client.get(f"/reports/json/{self.ids[0]}").data)
        db = M.connect(self.env["db_path"]); a = M.get_assessment(db, self.ids[0], self.uid); db.close()
        self.assertEqual(j["threat_level"], a["threat_level"]); self.assertAlmostEqual(j["threat_score"], a["threat_score"])

    def test_csv_exports(self):
        rows = list(csv.reader(io.StringIO(self.client.get("/reports/csv/history").get_data(as_text=True))))
        self.assertEqual(rows[0][:3], ["assessment_id", "location", "district"]); self.assertEqual(len(rows) - 1, len(self.ids))
        rows = list(csv.reader(io.StringIO(self.client.get("/reports/csv/predictions").get_data(as_text=True)))); self.assertEqual(len(rows) - 1, len(self.ids))
        m = self.client.get("/reports/csv/metrics").get_data(as_text=True); self.assertIn("roc_auc", m); self.assertIn("Adaptive Decision Fusion", m)
        self.assertEqual(self.client.get("/reports/csv/unknown").status_code, 404)

    def test_history_filters_compare_export(self):
        self.assertEqual(self.client.get("/history?level=NOPE").status_code, 200)
        r = self.client.get(f"/history/compare?a={self.ids[0]}&b={self.ids[1]}"); self.assertEqual(r.status_code, 200); self.assertIn(b"Difference", r.data)
        self.assertEqual(self.client.get(f"/history/compare?a={self.ids[0]}&b={self.ids[0]}").status_code, 302)
        self.assertIn("assessment_id", self.client.get("/history/export.csv").get_data(as_text=True))

    def test_all_pages_render(self):
        for u in ("/dashboard", "/datasets", "/assessment", "/geospatial", "/temporal", "/feature-fusion", "/models", "/decision-fusion", "/threat-classification", "/prioritisation",
                  "/police-stations", "/history", "/reports", "/profile", f"/datasets/{self.env['dataset_id']}"):
            self.assertEqual(self.client.get(u).status_code, 200, u)

    # ---- police stations
    def test_nearest_stations_sorted_by_distance(self):
        db = M.connect(self.env["db_path"]); M.clear_stations(db)
        M.add_stations(db, [{"name": "Far", "latitude": 20.0, "longitude": 80.0}, {"name": "Near", "latitude": 17.41, "longitude": 78.49}, {"name": "Mid", "latitude": 18.0, "longitude": 79.0}], "test")
        res = PS.nearest(db, 17.385, 78.4867, 3); db.close()
        self.assertEqual([s["name"] for s in res], ["Near", "Mid", "Far"]); self.assertEqual([s["distance_km"] for s in res], sorted(s["distance_km"] for s in res))
        self.assertIn("google.com/maps/dir", res[0]["directions_url"])

    def test_station_csv_validation(self):
        import pandas as pd
        st, skipped = PS.parse_csv(pd.DataFrame({"name": ["OK", "", "BadCoord", "Zero"], "latitude": [10, 11, "x", 0], "longitude": [20, 21, 22, 0], "phone": ["1", "2", "3", "4"]}))
        self.assertEqual([s["name"] for s in st], ["OK"]); self.assertEqual(len(skipped), 3)
        with self.assertRaises(ValueError): PS.parse_csv(pd.DataFrame({"foo": [1]}))

    def test_no_stations_means_honest_message_not_invented_data(self):
        db = M.connect(self.env["db_path"]); M.clear_stations(db); db.close()
        html = self.client.get(f"/history/{self.ids[0]}").get_data(as_text=True)
        self.assertIn("none are invented", html)

    def test_osm_parser_and_import_with_mocked_response(self):
        payload = {"elements": [{"type": "node", "lat": 17.9, "lon": 79.6, "tags": {"amenity": "police", "name": "Mock PS", "phone": "+91 1"}},
                                {"type": "way", "center": {"lat": 17.95, "lon": 79.55}, "tags": {"amenity": "police"}}]}
        st, unnamed = PS.parse_overpass(payload); self.assertEqual((len(st), unnamed), (1, 1))
        db = M.connect(self.env["db_path"]); M.clear_stations(db)
        n, dup, un = PS.import_osm(db, 17.9, 79.6, 10, fetcher=lambda *a: payload); n2, dup2, _ = PS.import_osm(db, 17.9, 79.6, 10, fetcher=lambda *a: payload)
        src = db.execute("SELECT source FROM police_stations").fetchone()[0]; db.close()
        self.assertEqual((n, n2, dup2), (1, 0, 1)); self.assertIn("OpenStreetMap", src)

    def test_station_upload_route_and_assessment_uses_it(self):
        d = self.env["districts"].iloc[5]; tok = H.csrf(self.client, "/police-stations")
        data = f"name,latitude,longitude\nUpload PS,{d.lat + 0.02},{d.lon + 0.02}\n"
        r = self.client.post("/police-stations/upload", data={"csrf_token": tok, "file": (io.BytesIO(data.encode()), "s.csv")}, content_type="multipart/form-data", follow_redirects=True)
        self.assertIn(b"Imported 1", r.data)
        r = self.client.post("/assessment", data=H.assessment_form(self.env, tok), follow_redirects=True); self.assertIn(b"Upload PS", r.data)
        r = self.client.post("/police-stations/upload", data={"csrf_token": tok, "file": (io.BytesIO(b"x"), "s.txt")}, content_type="multipart/form-data", follow_redirects=True)
        self.assertIn(b"Only .csv", r.data)


if __name__ == "__main__":
    unittest.main()
