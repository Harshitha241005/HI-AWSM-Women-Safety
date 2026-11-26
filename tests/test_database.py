import sqlite3
import unittest

import models as M
from tests import helpers as H


class TestDatabase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = H.get_env()

    def setUp(self):
        self.db = M.connect(self.env["db_path"])

    def tearDown(self):
        self.db.close()

    def test_required_tables_exist(self):
        names = {r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertTrue({"users", "datasets", "models", "safety_assessments", "assessment_predictions", "police_stations"} <= names)

    def test_unique_username_and_email(self):
        M.create_user(self.db, "A", "dbuser1", "dbuser1@x.com", "h")
        with self.assertRaises(sqlite3.IntegrityError): M.create_user(self.db, "B", "DBUSER1", "other@x.com", "h")     # case-insensitive
        with self.assertRaises(sqlite3.IntegrityError): M.create_user(self.db, "B", "dbuser2", "DBUSER1@x.com", "h")

    def test_cascade_delete_and_foreign_keys(self):
        uid = M.create_user(self.db, "C", "cascade", "cascade@x.com", "h")
        rec = {"location": "L", "district": "D01", "assessment_date": "2026-01-01", "assessment_time": "10:00", "geospatial_risk": .1, "temporal_risk": .2, "threat_score": .3,
               "threat_level": "LOW", "priority_level": "P4 - Low", "decision_fusion_output": {"a": 1}, "recommendations": ["x"]}
        aid = M.save_assessment(self.db, uid, rec, {"SVM": .3})
        self.assertEqual(M.get_assessment(self.db, aid, uid)["decision_fusion_output"], {"a": 1})
        self.assertIsNone(M.get_assessment(self.db, aid, uid + 999))                      # ownership enforced
        with self.assertRaises(sqlite3.IntegrityError): M.save_assessment(self.db, 987654, rec, {})
        self.db.execute("DELETE FROM users WHERE id = ?", (uid,)); self.db.commit()
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM safety_assessments WHERE id = ?", (aid,)).fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM assessment_predictions WHERE assessment_id = ?", (aid,)).fetchone()[0], 0)

    def test_query_filters_and_stats(self):
        uid = M.create_user(self.db, "F", "filt", "filt@x.com", "h")
        for lvl, pr, sc in (("LOW", "P4 - Low", .1), ("HIGH", "P1 - Critical", .9), ("MEDIUM", "P3 - Moderate", .4)):
            M.save_assessment(self.db, uid, {"location": "Loc " + lvl, "district": "D1", "assessment_date": "2026-02-01", "assessment_time": "09:00", "geospatial_risk": .1, "temporal_risk": .1, "threat_score": sc,
                                             "threat_level": lvl, "priority_level": pr, "decision_fusion_output": {}, "recommendations": []}, {})
        self.assertEqual(len(M.query_assessments(self.db, uid, level="HIGH")), 1)
        self.assertEqual(len(M.query_assessments(self.db, uid, priority="P1")), 1)
        self.assertEqual(len(M.query_assessments(self.db, uid, q="Loc")), 3)
        self.assertEqual(len(M.query_assessments(self.db, uid, date_from="2026-03-01")), 0)
        s = M.assessment_stats(self.db, uid); self.assertEqual((s["total"], s["low"], s["medium"], s["high"], s["p1"]), (3, 1, 1, 1, 1))
        self.assertAlmostEqual(s["avg_score"], round((.1 + .9 + .4) / 3, 3))

    def test_sql_injection_is_inert(self):
        uid = M.create_user(self.db, "I", "inj", "inj@x.com", "h")
        self.assertEqual(M.query_assessments(self.db, uid, q="'; DROP TABLE users; --"), [])
        self.assertIsNotNone(M.find_user(self.db, "inj"))

    def test_trained_models_recorded(self):
        ms = M.current_models(self.db); names = [m["model_name"] for m in ms]
        self.assertEqual(names, ["SVM", "Random Forest", "XGBoost", "ANN", "LSTM", "Adaptive Decision Fusion"])
        self.assertTrue(all("roc_auc" in m["test_metrics"] for m in ms))

    def test_station_crud(self):
        M.clear_stations(self.db)
        self.assertEqual(M.add_stations(self.db, [{"name": "X", "latitude": 1, "longitude": 2}], "test"), 1)
        self.assertEqual(M.station_count(self.db), 1); M.clear_stations(self.db, "test"); self.assertEqual(M.station_count(self.db), 0)


if __name__ == "__main__":
    unittest.main()
