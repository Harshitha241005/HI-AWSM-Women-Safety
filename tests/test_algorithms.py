import unittest

import numpy as np
import pandas as pd

import config as C
from algorithms import adaptive_decision_fusion as FUS
from algorithms import feature_fusion as FF
from algorithms import geospatial_intelligence as GEO
from algorithms import temporal_analysis as TEMP
from algorithms import threat_classifier as TC
from algorithms.lstm_numpy import gradient_check
from services import dataset_service as DS
from services import preprocessing_service as P


class TestAlgorithms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.crime, cls.districts = DS.generate_synthetic(n_districts=6, years=range(2012, 2019), seed=3)
        cls.crime = GEO.add_totals(cls.crime)
        cls.train, cls.val, cls.test = FF.split_years(range(2012, 2019))

    def test_haversine_known_distance(self):
        d = GEO.haversine_km(28.6139, 77.2090, 19.0760, 72.8777)           # Delhi -> Mumbai
        self.assertAlmostEqual(float(d), 1153, delta=20)
        self.assertAlmostEqual(float(GEO.haversine_km(10, 20, 10, 20)), 0.0, places=6)

    def test_rg_scaled_and_training_only(self):
        rg = GEO.compute_rg(self.crime, self.train)
        self.assertAlmostEqual(rg.max(), 1.0); self.assertTrue((rg >= 0).all())
        c2 = self.crime.copy(); c2.loc[c2.year.isin(self.test), "weighted"] *= 1000
        self.assertTrue(np.allclose(rg, GEO.compute_rg(c2, self.train)))

    def test_tc_scaled(self):
        tc = TEMP.compute_tc(self.crime, self.train)
        self.assertAlmostEqual(tc.min(), 0.0, places=6); self.assertAlmostEqual(tc.max(), 1.0, places=6)
        self.assertEqual(len(tc), 12 * C.N_SLOTS)

    def test_temporal_helpers(self):
        self.assertEqual(len(TEMP.monthly_frequency(self.crime)), 12); self.assertEqual(len(TEMP.slot_frequency(self.crime)), 8)
        self.assertEqual(np.array(TEMP.heatmap(self.crime)).shape, (12, 8)); self.assertEqual(TEMP.slot_of_hour(23), 7)

    def test_split_is_chronological_and_needs_five_years(self):
        self.assertTrue(max(self.train) < min(self.val) and max(self.val) < min(self.test))
        with self.assertRaises(ValueError): FF.split_years([2020, 2021, 2022, 2023])

    def test_no_leakage_in_recent_history_features(self):
        rg, tc, sev = GEO.compute_rg(self.crime, self.train), TEMP.compute_tc(self.crime, self.train), GEO.severe_share(self.crime, self.train)
        a = FF.build_frame(self.crime, self.districts, rg, tc, sev, self.train)
        c2 = self.crime.copy(); c2.loc[(c2.year == 2018) & (c2.month == 12) & (c2.slot == 0) & (c2.district_id == 0), "total"] += 50
        b = FF.build_frame(c2, self.districts, rg, tc, sev, self.train)
        i = a.index[(a.year == 2018) & (a.month == 12) & (a.slot == 0) & (a.district_id == 0)][0]
        self.assertEqual(a.loc[i, "lag1"], b.loc[i, "lag1"]); self.assertNotEqual(a.loc[i + 1, "lag1"], b.loc[i + 1, "lag1"])

    def test_decision_fusion(self):
        w = FUS.adaptive_weights({"A": 0.80, "B": 0.90, "C": 0.95, "D": None})
        self.assertAlmostEqual(sum(w.values()), 1.0); self.assertEqual(w["D"], 0.0); self.assertTrue(w["C"] > w["B"] > w["A"])
        p, used = FUS.fuse({"A": 0.2, "B": 0.8, "C": None, "D": None}, {"A": 0.5, "B": 0.5, "C": 0.0, "D": 0.0})
        self.assertAlmostEqual(p, 0.5); self.assertAlmostEqual(sum(used.values()), 1.0)
        with self.assertRaises(ValueError): FUS.fuse({"A": None}, {"A": 1.0})

    def test_classification_and_priority(self):
        self.assertEqual([TC.classify(x, 0.2, 0.5) for x in (0.1, 0.3, 0.9)], ["LOW", "MEDIUM", "HIGH"])
        self.assertEqual(TC.assign_priority("HIGH", 0.9), "P1 - Critical"); self.assertEqual(TC.assign_priority("LOW", 0.9), "P3 - Moderate")
        self.assertEqual(TC.assign_priority("HIGH", 0.1), "P3 - Moderate"); self.assertEqual(TC.assign_priority("LOW", 0.05), "P4 - Low")
        self.assertAlmostEqual(TC.emergency_priority_score(1.0, 0.0), 0.7)
        t1, t2 = TC.choose_thresholds(np.array([0, 0, 0, 1, 1, 1, 0, 1]), np.array([.1, .2, .3, .7, .8, .9, .4, .6])); self.assertLess(t1, t2)
        self.assertTrue(TC.recommendations("HIGH", "P1 - Critical", 7, "Walking", {"name": "PS", "distance_km": 1.2}))

    def test_lstm_gradients_match_finite_differences(self):
        self.assertLess(gradient_check(), 1e-5)

    def test_preprocessing_annual_totals_are_preserved(self):
        rng = np.random.default_rng(0); rows = []
        for d in range(4):
            for y in range(2012, 2019):
                rows.append({"STATE/UT": "S", "DISTRICT": f"Dist{d}", "YEAR": y, "Rape (Sec. 376 IPC)": int(rng.integers(5, 50)), "Kidnapping & Abduction of Women": int(rng.integers(5, 50)),
                             "Dowry Deaths": 1, "Assault on Women with intent to outrage her Modesty": 10, "Insult to the Modesty of Women": 3, "Cruelty by Husband or his Relatives": 30, "Importation of Girls from Foreign Country": 0})
        df = pd.DataFrame(rows); rep = P.analyze(df)
        self.assertEqual(rep["temporal_source"], "assumed_month_and_slot_profile"); self.assertTrue(rep["warnings"])
        crime, dist, rep2 = P.preprocess(df)
        self.assertEqual(int(crime["Rape"].sum()), int(df["Rape (Sec. 376 IPC)"].sum())); self.assertEqual(len(crime), 4 * 7 * 96)

    def test_preprocessing_cleaning_and_validation(self):
        df = pd.DataFrame({"district": ["A", "A", "B", None], "year": [2020, 2020, 2020, 2020], "Rape": [5, 5, "x", 1], "Kidnapping": [1, 1, 2, 3], "Dowry": [0, 0, 1, 1],
                           "Assault outrage": [2, 2, 2, 2], "month": [1, 1, 1, 1], "time_slot": [0, 0, 1, 2]})
        crime, dist, rep = P.preprocess(df)
        self.assertEqual(rep["cleaning"]["duplicate_rows_removed"], 1); self.assertEqual(rep["cleaning"]["rows_dropped_missing_key_fields"], 1)
        self.assertEqual(rep["cleaning"]["non_numeric_or_missing_counts_set_to_0"], 1)
        with self.assertRaises(ValueError): P.preprocess(pd.DataFrame({"district": ["A"], "year": [2020], "Rape": [1]}))      # too few crime columns
        with self.assertRaises(ValueError): P.preprocess(pd.DataFrame({"x": [1]}))

    def test_synthetic_dataset_is_labelled(self):
        self.assertIn("NOT real", DS.SYNTH_LABEL); self.assertTrue(self.districts["district"].str.match(r"^D\d\d$").all())


if __name__ == "__main__":
    unittest.main()
