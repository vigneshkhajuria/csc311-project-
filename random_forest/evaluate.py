"""Final evaluation of the selected forest.

python random_forest/evaluate.py oof    # development OOF metrics for the selected configuration
python random_forest/evaluate.py test   # refit on all 696 dev rows, score the 174 reserved rows ONCE

Reads the frozen selection from results/best_config.json.
"""
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support)
from threadpoolctl import threadpool_limits

from common import FIXED, LABELS, PROFILES, RESULTS, evaluate, node_count, summarize
import pandas as pd

sys_path_root = None


def class_report(y, pred, proba):
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=list(LABELS), zero_division=0)
    return dict(
        accuracy=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"),
        log_loss=log_loss(y, proba, labels=list(LABELS)),
        correct=int((y == pred).sum()), total=int(len(y)),
        per_class={c: dict(precision=p[i], recall=r[i], f1=f[i], support=int(s[i]))
                   for i, c in enumerate(LABELS)},
        confusion=confusion_matrix(y, pred, labels=list(LABELS)).tolist(),
    )


def main():
    best = json.loads((RESULTS / "best_config.json").read_text())
    params, profile, seed = best["params"], best["profile"], best["seed"]
    with threadpool_limits(limits=1):
        if sys.argv[1] == "oof":
            from common import data
            _, y, _, _ = data()
            rows, proba = evaluate(params, profile, seed, stage="selected", oof=True)
            pred = np.array(LABELS)[proba.argmax(1)]
            folds = pd.DataFrame(rows)
            summ = summarize(folds).iloc[0].to_dict()
            out = dict(params=params, profile=profile, seed=seed,
                       folds=folds.drop(columns=["params"]).to_dict("records"),
                       cv_summary=summ, oof=class_report(y, pred, proba))
            (RESULTS / "evaluation.json").write_text(json.dumps(out, indent=2, default=float))
            print(json.dumps(out["oof"], indent=2, default=float))
        elif sys.argv[1] == "test":
            sys.path.insert(0, str(RESULTS.parents[1]))
            from data_split import load_training_data, respondent_split, separate_xy_groups
            from preprocessing import SurveyPreprocessor
            frame = load_training_data()
            dev, test = respondent_split(frame)
            Xd, yd, gd = separate_xy_groups(frame.iloc[dev].reset_index(drop=True))
            Xt, yt, gt = separate_xy_groups(frame.iloc[test].reset_index(drop=True))
            assert len(yd) == 696 and len(yt) == 174 and set(gd).isdisjoint(gt)
            prep = SurveyPreprocessor(PROFILES[profile]).fit(Xd)  # dev rows only
            model = RandomForestClassifier(random_state=seed, **FIXED, **params).fit(
                prep.transform(Xd), yd)
            proba = model.predict_proba(prep.transform(Xt))
            pred = model.classes_[proba.argmax(1)]
            out = dict(params=params, profile=profile, seed=seed, n_dev=len(yd), n_test=len(yt),
                       n_features=prep.n_features_out_, nodes=node_count(model),
                       test=class_report(yt, pred, proba))
            # feature importances of the frozen model (MDI) for the write-up
            names = prep.get_feature_names_out()
            order = np.argsort(model.feature_importances_)[::-1][:15]
            out["top_importances"] = [(str(names[i]), float(model.feature_importances_[i]))
                                      for i in order]
            (RESULTS / "test_results.json").write_text(json.dumps(out, indent=2, default=float))
            print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
