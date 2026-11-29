from dataclasses import replace
import itertools
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
import unittest

import numpy as np
import pandas as pd

from data_split import development_data, grouped_cv, separate_xy_groups
from preprocessing import FEATURE_COLUMNS, PreprocessingConfig, SurveyPreprocessor, is_missing, multi_select, parse_price
from preprocessing_experiments import encode_fold


def frame(*rows):
    return pd.DataFrame([{column: row.get(field) for field, column in FEATURE_COLUMNS.items()}
                         for row in rows], columns=list(FEATURE_COLUMNS.values()))


class ParsingTests(unittest.TestCase):
    def test_prices(self):
        expected = {
            "100": 100, "$1,250.75": 1250.75, "CAD 80": 80, "10 000": 10000, "$.50": .5,
            20.50: 20.50, "8£": 8, "1.5k": 1500, "100-200$": 150, "$25 – $40": 32.5,
            "100 CAD to 200 CAD": 150, "Twenty-five dollars": 25, "Thirty dollars": 30,
            "Nothing": 0, "I would not pay to watch in person": 0, "at most $200": 200,
            "$999,999,999": 999999999,
        }
        for value, result in expected.items():
            with self.subTest(value=value):
                self.assertEqual(parse_price(value)[0], result)
        invalid = ["not much", "very willing", "not interested", "1 to 10 scale probably 1",
                   "Nothing, unless with friends, then $100", "$40 or $150", "200-100",
                   "-100", "$-10", "USD 10 to CAD 15", "99,99", "1e20", "9" * 500, None]
        for value in invalid:
            with self.subTest(value=value):
                self.assertTrue(np.isnan(parse_price(value)[0]))

    def test_normalization(self):
        self.assertEqual(multi_select(" Winter, spring ; WINTER "), ["spring", "winter"])
        self.assertTrue(is_missing("song", " None. "))
        self.assertTrue(is_missing("food", pd.NA))
        self.assertFalse(is_missing("price", "nothing"))
        self.assertFalse(is_missing("feeling", "nothing"))
        self.assertFalse(is_missing("music", "No particular type"))


class PreprocessorTests(unittest.TestCase):
    def setUp(self):
        self.train = frame(dict(ease=2.5, strategy="Disagree", season="Winter, Summer",
                                food="Hot dogs", colour="Grey and blue", price="$100"),
                           dict(ease=7.5, strategy=" AGREE ", season="Summer", food="hotdog",
                                colour="RED", price="none"))
        self.config = PreprocessingConfig(min_df=1, scale_numeric=False, price="raw")

    def test_encoding_and_alignment(self):
        prep = SurveyPreprocessor(self.config).fit(self.train)
        source = pd.concat([self.train, frame(dict(ease=11, strategy="Unseen", season="Singular",
                                                   food="newtoken", colour="chartreuse"), {})])
        source.index = [8, 5, 5, 1]
        with_extra = source.assign(id=["a", "b", "c", "d"], label="Baseball")
        actual = prep.transform(with_extra[with_extra.columns[::-1]])
        np.testing.assert_array_equal(actual, prep.transform(source))
        np.testing.assert_array_equal(actual, prep.transform(source))
        names = prep.get_feature_names_out()
        self.assertEqual(len(set(names)), prep.n_features_out_)
        self.assertEqual(actual.shape, (4, prep.n_features_out_))
        self.assertTrue(np.isfinite(actual).all())
        columns = dict(zip(names, actual.T))
        for name, expected in {
            "ease": [2.5, 7.5, 5, 5], "ease:<missing>": [0, 0, 1, 1],
            "strategy": [2, 4, 3, 3], "strategy:<missing>": [0, 0, 1, 1],
            "season:winter": [1, 0, 0, 0], "season:summer": [1, 1, 0, 0],
            "food:hotdog": [1, 1, 0, 0], "colour:gray": [1, 0, 0, 0],
            "colour:<other>": [0, 0, 1, 0], "price": [100, 0, 50, 50],
        }.items():
            np.testing.assert_array_equal(columns[name], expected)
        self.assertEqual(prep.transform(source.iloc[:0]).shape, (0, len(names)))
        with self.assertRaises(ValueError):
            prep.transform(source.drop(columns=FEATURE_COLUMNS["song"]))

    def test_onehot_tfidf_and_all_missing_training(self):
        prep = SurveyPreprocessor(replace(self.config, likert="onehot", text_weight="tfidf"))
        data = frame({"food": "pizza pizza beer", "strategy": "Agree"}, {"food": "beer"}, {})
        matrix = prep.fit(data).transform(data)
        names = list(prep.get_feature_names_out())
        np.testing.assert_array_equal(matrix[:, names.index("strategy:agree")], [1, 0, 0])
        np.testing.assert_array_equal(matrix[:, names.index("strategy:<missing>")], [0, 1, 1])
        weighted = np.array([np.log(4 / 3) + 1, 2 * (np.log(4 / 2) + 1)])
        np.testing.assert_allclose(matrix[0, [names.index("food:beer"), names.index("food:pizza")]],
                                   weighted / np.linalg.norm(weighted))
        blank = frame({})
        self.assertTrue(np.isfinite(prep.fit(blank).transform(data)).all())

    def test_finite_extremes(self):
        for price, scaling in itertools.product(("raw", "clip", "log"), (True, False)):
            prep = SurveyPreprocessor(replace(self.config, price=price, scale_numeric=scaling))
            raw = frame({"price": "1" + "0" * 308}, {"price": "0"}, {})
            self.assertTrue(np.isfinite(prep.fit(raw).transform(raw)).all())

    def test_fold_isolation_and_frozen_state(self):
        X, y, groups = separate_xy_groups(development_data())
        train, val = next(grouped_cv(groups))
        X.loc[val, FEATURE_COLUMNS["food"]] = "validationonly"
        X.loc[val, FEATURE_COLUMNS["ease"]] = "10"
        X.loc[val, FEATURE_COLUMNS["season"]] = "validationonly"
        fitted, train_encoded, val_encoded = encode_fold(X, train, val, PreprocessingConfig())
        independent = SurveyPreprocessor().fit(X.iloc[train])
        self.assertEqual(fitted._state, independent._state)
        self.assertEqual((len(train_encoded), len(val_encoded)), (len(train), len(val)))
        self.assertFalse(any("validationonly" in name for name in fitted.get_feature_names_out()))
        before = fitted.transform(X.iloc[train])
        fitted.transform(frame({"ease": 0, "food": "anotherunseen"}))
        self.assertEqual(fitted._state, independent._state)
        np.testing.assert_array_equal(before, fitted.transform(X.iloc[train]))

    def test_serialization_and_inference_dependencies(self):
        X, _, _ = separate_xy_groups(development_data())
        prep = SurveyPreprocessor().fit(X)
        batch = X.iloc[:60]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "params.npz"
            prep.save(path)
            loaded = SurveyPreprocessor.load(path)
            start = perf_counter()
            actual = loaded.transform(batch)
            elapsed = perf_counter() - start
            np.testing.assert_array_equal(prep.transform(batch), actual)
            np.testing.assert_array_equal(prep.get_feature_names_out(), loaded.get_feature_names_out())
            self.assertLess(path.stat().st_size, 100_000)
            self.assertLess(elapsed, 1.0)
            code = """
import sys
class BlockML:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'sklearn', 'torch', 'tensorflow'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockML())
from preprocessing import FEATURE_COLUMNS, SurveyPreprocessor
import pandas as pd
raw = pd.DataFrame({col: [None] * 60 for col in FEATURE_COLUMNS.values()})
assert SurveyPreprocessor.load(sys.argv[1]).transform(raw).shape[0] == 60
"""
            subprocess.run([sys.executable, "-c", code, str(path)], check=True)
            print(f"Development artifact {path.stat().st_size} bytes, 60-row transform {elapsed:.4f} s")
