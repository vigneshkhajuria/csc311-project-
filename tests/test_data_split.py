import unittest

import numpy as np

from data_split import development_data, grouped_cv, load_training_data, respondent_split, separate_xy_groups


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = load_training_data()

    def test_canonical_partition(self):
        dev, test = respondent_split(self.frame)
        expected_ids = np.random.default_rng(42).permutation(self.frame.id.unique())[:58]
        np.testing.assert_array_equal(test, np.flatnonzero(self.frame.id.isin(expected_ids)))
        for first, second in zip((dev, test), respondent_split(self.frame)):
            np.testing.assert_array_equal(first, second)
        self.assertEqual((len(dev), len(test)), (696, 174))
        dev_ids, test_ids = self.frame.id.iloc[dev], self.frame.id.iloc[test]
        self.assertEqual((dev_ids.nunique(), test_ids.nunique()), (232, 58))
        self.assertTrue(set(dev_ids).isdisjoint(test_ids))
        np.testing.assert_array_equal(np.sort(np.r_[dev, test]), np.arange(870))

    def test_grouped_coverage(self):
        X, y, groups = separate_xy_groups(development_data())
        self.assertEqual(X.shape, (696, 12))
        self.assertEqual(len(y), len(groups))
        folds = list(grouped_cv(groups))
        self.assertEqual(len(folds), 5)
        for (train, val), (train_repeat, val_repeat) in zip(folds, grouped_cv(groups)):
            self.assertTrue(set(groups[train]).isdisjoint(groups[val]))
            np.testing.assert_array_equal(np.sort(np.r_[train, val]), np.arange(len(groups)))
            np.testing.assert_array_equal(train, train_repeat)
            np.testing.assert_array_equal(val, val_repeat)
        np.testing.assert_array_equal(np.sort(np.concatenate([val for _, val in folds])), np.arange(696))
