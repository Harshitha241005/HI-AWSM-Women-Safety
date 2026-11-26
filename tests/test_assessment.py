import json
import unittest

import models as M
from tests import helpers as H


class TestAssessment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = H.get_env(); cls.app = cls.env["app"]
        cls.client = H.register_and_login(cls.app, "assessor")
        cls.tok = H.csrf(cls.client, "/assessment")

    def _post(self, **kw):
        return self.client.post("/assessment", data=H.assessment_form(self.env, self.tok, **kw), follow_redirects=True)

    def _latest(self, user="assessor"):
        db = M.connect(self.env["db_path"])
        uid = M.find_user(db, user)["id"]; rows = M.query_assessments(db, uid, limit=1)
        a = M.get_assessment(db, rows[0]["id"], uid); db.close(); return a

    def test_assessment_is_saved_and_consistent(self):
        r = self._post(); self.assertEqual(r.status_code, 200); self.assertIn(b"Threat level", r.data)
        a = self._latest()
        self.assertTrue(0 <= a["threat_score"] <= 1 and 0 <= a["geospatial_risk"] <= 1 and 0 <= a["temporal_risk"] <= 1)
        self.assertIn(a["threat_level"], ("LOW", "MEDIUM", "HIGH")); self.assertRegex(a["priority_level"], r"^P[1-4] - ")
        dfo = a["decision_fusion_output"]
        self.assertAlmostEqual(sum(dfo["weights_used"].values()), 1.0, places=6)
        fused = sum(dfo["weights_used"][k] * dfo["model_predictions"][k] for k in dfo["weights_used"])
        self.assertAlmostEqual(fused, a["threat_score"], places=6)                    # stored score = weighted fusion of stored predictions
        level = a["threat_level"]
        self.assertEqual(level, "HIGH" if a["threat_score"] >= dfo["tau2"] else "MEDIUM" if a["threat_score"] >= dfo["tau1"] else "LOW")
        if level == "LOW": self.assertTrue(a["priority_level"][1] in "34")           # LOW is never above P3
        if level == "HIGH": self.assertTrue(a["priority_level"][1] in "123")         # HIGH is never below P3
        self.assertTrue(a["recommendations"]); self.assertTrue(a["explanation"]["summary"])

    def test_recent_incidents_raise_the_score(self):
        self._post(assessment_time="13:00", recent_counts="0,0,0,0,0,0"); low = self._latest()["threat_score"]
        self._post(assessment_time="13:00", recent_counts="9,9,9,9,9,9"); high = self._latest()["threat_score"]
        self.assertGreater(high, low)

    def test_invalid_inputs(self):
        for kw, msg in ((dict(assessment_date="bad"), b"valid assessment date"), (dict(assessment_time="99:99"), b"valid assessment time"),
                        (dict(recent_counts="1,2,3"), b"exactly 6"), (dict(latitude="abc"), b"must be numbers"), (dict(district_id="", latitude="", longitude=""), b"Select a district"),
                        (dict(district_id="", latitude="-30", longitude="140"), b"outside|from the nearest district")):
            r = self._post(**kw)
            import re
            self.assertTrue(re.search(msg, r.data), (kw, msg))

    def test_records_are_private_to_each_user(self):
        self._post(); aid = self._latest()["id"]
        other = H.register_and_login(self.app, "intruder")
        self.assertEqual(other.get(f"/history/{aid}").status_code, 404)
        self.assertEqual(other.get(f"/reports/pdf/{aid}").status_code, 404)
        self.assertEqual(other.get(f"/reports/json/{aid}").status_code, 404)
        self.assertEqual(self.client.get(f"/history/{aid}").status_code, 200)

    def test_records_persist_in_the_database_file(self):
        self._post(); aid = self._latest()["id"]
        db = M.connect(self.env["db_path"])                                          # a brand-new connection = "after restart"
        n = db.execute("SELECT COUNT(*) FROM safety_assessments WHERE id = ?", (aid,)).fetchone()[0]; db.close()
        self.assertEqual(n, 1)

    def test_locate_api(self):
        d = self.env["districts"].iloc[3]
        j = self.client.get(f"/api/locate?lat={d.lat}&lon={d.lon}").get_json()
        self.assertEqual(j["district_id"], int(d.district_id)); self.assertTrue(j["within_coverage"])


if __name__ == "__main__":
    unittest.main()
