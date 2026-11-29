from dataclasses import replace
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data_split import LABELS, load_training_data, respondent_split
from neural_network.evaluate import oof_metrics
from neural_network.train import BASELINE, DevelopmentCV, fit_mlp, parameter_count, summarize
from neural_network.tune import choose
from preprocessing import FEATURE_COLUMNS


class MLPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cv = DevelopmentCV()
        cls.config = replace(BASELINE, hidden=(16, 8), epochs=3)

    def test_development_boundary_and_groups(self):
        raw = load_training_data()
        dev, reserve = respondent_split(raw)
        self.assertEqual(len(self.cv.y), 696)
        self.assertEqual(len(reserve), 174)
        self.assertEqual(list(self.cv.X.columns), list(FEATURE_COLUMNS.values()))
        np.testing.assert_array_equal(self.cv.groups, raw.id.iloc[dev].to_numpy())
        self.assertTrue(set(self.cv.groups).isdisjoint(raw.id.iloc[reserve]))
        for train, val in self.cv.folds:
            self.assertTrue(set(self.cv.groups[train]).isdisjoint(self.cv.groups[val]))

    def test_encoder_fit_excludes_validation_only_word(self):
        cv = DevelopmentCV()
        train, val = cv.folds[0]
        original = cv.encoded_fold("default", 0)
        cv.X.loc[val, FEATURE_COLUMNS["food"]] = "validationonlysentineltoken"
        cv._encoded.clear()
        changed_train, changed_val = cv.encoded_fold("default", 0)
        np.testing.assert_array_equal(original[0], changed_train)
        self.assertEqual(changed_val.shape, (len(val), changed_train.shape[1]))
        self.assertIs(cv.encoded_fold("default", 0)[0], changed_train)

    def test_mlp_shapes_classes_reproducibility_and_parameters(self):
        train, val = self.cv.folds[0]
        X_train, X_val = self.cv.encoded_fold("default", 0)
        with threadpool_limits(limits=1):
            model, _, _ = fit_mlp(X_train, self.cv.y[train], self.config)
            repeat, _, _ = fit_mlp(X_train, self.cv.y[train], self.config)
        probabilities = model.predict_proba(X_val)
        self.assertEqual(model.n_features_in_, X_train.shape[1])
        self.assertEqual(model.n_iter_, self.config.epochs)
        self.assertEqual(tuple(model.classes_), LABELS)
        self.assertEqual(probabilities.shape, (len(val), 3))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        np.testing.assert_array_equal(model.predict(X_val), np.asarray(LABELS)[probabilities.argmax(axis=1)])
        np.testing.assert_array_equal(probabilities, repeat.predict_proba(X_val))
        self.assertEqual(parameter_count(X_train.shape[1], self.config.hidden),
                         sum(p.size for p in (*model.coefs_, *model.intercepts_)))

    def test_complete_oof_and_sample_standard_deviations(self):
        with threadpool_limits(limits=1):
            rows, _, oof = self.cv.run(self.config)
        coverage = np.bincount(np.concatenate([v for _, v in self.cv.folds]))
        np.testing.assert_array_equal(coverage, np.ones(696))
        self.assertEqual(rows.val_rows.sum(), 696)
        self.assertEqual(oof.shape, (696, 3))
        np.testing.assert_allclose(oof.sum(axis=1), 1.0)
        self.assertEqual(sum(map(sum, oof_metrics(self.cv.y, oof)["confusion_matrix"])), 696)
        actual = summarize(rows).iloc[0]
        self.assertAlmostEqual(actual.val_macro_f1_mean, np.mean(rows.val_macro_f1))
        self.assertAlmostEqual(actual.val_macro_f1_std, np.std(rows.val_macro_f1, ddof=1))

    def test_selection_prefers_smaller_model_only_within_margin(self):
        candidates = pd.DataFrame([
            ["best", .920, 0.03, .920, 1000],
            ["close", .918, 0.02, .918, 900],
            ["too_far", .916, 0.01, .917, 500],
        ], columns=["config_id", "val_macro_f1_mean", "val_macro_f1_std",
                    "val_accuracy_mean", "parameters_mean"])
        self.assertEqual(choose(candidates), "close")

    def test_known_aggregate_metrics(self):
        truth = np.array([*LABELS, LABELS[0]])
        probabilities = np.array([[.8, .1, .1], [.2, .1, .7], [.1, .1, .8], [.6, .2, .2]])
        result = oof_metrics(truth, probabilities)
        self.assertEqual(result["confusion_matrix"], [[2, 0, 0], [0, 0, 1], [0, 0, 1]])
        self.assertAlmostEqual(result["accuracy"], .75)
        self.assertAlmostEqual(result["macro_f1"], (1 + 0 + 2 / 3) / 3)
        self.assertAlmostEqual(result["log_loss"], -np.log([.8, .1, .8, .6]).mean())


if __name__ == "__main__":
    unittest.main()
