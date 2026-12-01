import unittest

import numpy as np
import pandas as pd

from doomscroll import audit, eda, modeling, readiness, report
from doomscroll.generate import build_dataframe
from doomscroll.simulate import simulate_impressions
from doomscroll.targets import COLUMNS, LATE_NIGHT, STRUCTURE


class SyntheticDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = build_dataframe()

    def test_schema_and_structure(self):
        df = self.df
        self.assertEqual(list(df.columns), COLUMNS)
        a = audit.run_audit(df)
        self.assertEqual(a["n_rows"], STRUCTURE["n_rows"])
        self.assertEqual(a["n_users"], STRUCTURE["n_users"])
        self.assertEqual((a["n_apps"], a["n_categories"]), (12, 6))
        self.assertEqual((a["rows_per_user_min"], a["rows_per_user_max"]), (7, 37))
        self.assertAlmostEqual(a["rows_per_user_mean"], 20.0)
        self.assertEqual((a["missing_cells"], a["duplicate_rows"]), (0, 0))
        self.assertTrue(a["session_id_unique"])

    def test_late_night_count(self):
        self.assertEqual(int(self.df["is_late_night"].sum()), LATE_NIGHT["n"])

    def test_deterministic(self):
        pd.testing.assert_frame_equal(self.df, build_dataframe())

    def test_reproduces_paper_statistics(self):
        a = audit.run_audit(self.df)
        cmp_ = report.compare_with_paper(
            self.df, a, eda.duration_summary(self.df), eda.by_category(self.df),
            eda.late_night(self.df), eda.correlations(self.df))
        bad = cmp_[~cmp_["within_tolerance"]]
        self.assertTrue(bad.empty, bad.to_string())


class Readiness(unittest.TestCase):
    def test_session_file_is_not_ready(self):
        r = readiness.assess(build_dataframe())
        self.assertFalse(r["ready_for_supervised_pre_play_model"])
        self.assertIn("session_duration_min", r["leaky_for_pre_play"])
        self.assertNotIn("start_hour", r["leaky_for_pre_play"])

    def test_richer_file_is_ready(self):
        df = build_dataframe().assign(y=0, declared_stop_min=15, video_id="v1", cut_density=3.0)
        self.assertTrue(readiness.assess(df)["ready_for_supervised_pre_play_model"])


class Modeling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = simulate_impressions(n_users=40, per_user=40, seed=3)

    def test_rejects_session_level_data(self):
        with self.assertRaises(ValueError):
            modeling.validate(build_dataframe())

    def test_cost_threshold(self):
        self.assertAlmostEqual(modeling.cost_threshold(3, 1), 0.75)

    def test_threshold_respects_recall_floor(self):
        rng = np.random.default_rng(0)
        y = rng.binomial(1, 0.3, 2000)
        p = np.clip(0.3 * y + rng.normal(0.3, 0.2, 2000), 0, 1)
        thr = modeling.pick_threshold(y, p, min_recall=0.4, min_positive_predictions=20)
        self.assertGreaterEqual(modeling.score(y, p, thr)["recall"], 0.4)

    def test_grouped_folds_never_split_a_user(self):
        for tr, te in modeling.grouped_folds(self.sim, 4):
            self.assertFalse(set(self.sim.iloc[tr]["user_id"]) & set(self.sim.iloc[te]["user_id"]))

    def test_chronological_split_is_time_ordered(self):
        tr, va, te = modeling.chronological_split(self.sim)
        for u, g in te.groupby("user_id"):
            self.assertLess(tr[tr.user_id == u]["_t"].max(), va[va.user_id == u]["_t"].min())
            self.assertLess(va[va.user_id == u]["_t"].max(), g["_t"].min())

    def test_end_to_end_runs(self):
        m = pd.concat([modeling.grouped_cv(self.sim, 3), modeling.chronological_within_user(self.sim)])
        s = modeling.summarise(m)
        self.assertEqual(set(s["model"]), {"majority_baseline", "logistic_regression",
                                           "random_forest", "hist_gradient_boosting"})
        self.assertTrue((m.loc[m.model == "majority_baseline", "precision"] == 0).all())


if __name__ == "__main__":
    unittest.main()
