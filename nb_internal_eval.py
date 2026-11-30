"""
Standardized-metrics supplement for the Naive Bayes model (run from repo root after nb_final.py):
  * mean CV TRAINING accuracy for the final configuration
  * ONE-TIME internal test evaluation: encoder + model are fit on all 696 development rows with the
    configuration already chosen by nb_tune.py, then scored on the 174 reserved rows. Nothing is tuned on them.
"""
import json, numpy as np, pandas as pd
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import accuracy_score, f1_score, log_loss, confusion_matrix, precision_recall_fscore_support
from data_split import load_training_data, respondent_split, grouped_cv, separate_xy_groups
from preprocessing import SurveyPreprocessor, PreprocessingConfig

R = "results/naive_bayes"; fin = json.load(open(f"{R}/final_stats.json"))
assert fin["final_variant"] == "complement"
cfg, alpha = PreprocessingConfig(**fin["config"]), fin["hp"]
frame = load_training_data(); dev_pos, test_pos = respondent_split(frame)
dev, test = frame.iloc[dev_pos].reset_index(drop=True), frame.iloc[test_pos].reset_index(drop=True)
Xd, yd, gd = separate_xy_groups(dev); Xt, yt, gt = separate_xy_groups(test)
assert set(gd).isdisjoint(set(gt)) and len(dev) == 696 and len(test) == 174

tr_acc = []                                              # mean CV training accuracy (final config, team folds)
for tr, va in grouped_cv(gd):
    enc = SurveyPreprocessor(cfg).fit(Xd.iloc[tr]); m = ComplementNB(alpha=alpha).fit(enc.transform(Xd.iloc[tr]), yd[tr])
    tr_acc.append(accuracy_score(yd[tr], m.predict(enc.transform(Xd.iloc[tr]))))

enc = SurveyPreprocessor(cfg).fit(Xd); model = ComplementNB(alpha=alpha).fit(enc.transform(Xd), yd)   # refit on ALL development rows
P = model.predict_proba(enc.transform(Xt)); pred = model.classes_[P.argmax(1)]; C = model.classes_
Pc = np.clip(P, 1e-6, 1); Pc /= Pc.sum(1, keepdims=True)
p, r, f, _ = precision_recall_fscore_support(yt, pred, labels=C)
out = dict(cv_train_acc_mean=float(np.mean(tr_acc)), cv_train_acc_sd=float(np.std(tr_acc, ddof=1)), cv_train_acc_folds=[round(a, 4) for a in tr_acc],
           n_test_rows=len(test), n_test_respondents=int(len(set(gt))),
           test_acc=accuracy_score(yt, pred), test_macro_f1=f1_score(yt, pred, average="macro"), test_log_loss=log_loss(yt, Pc, labels=C),
           test_per_class={c: dict(precision=round(a, 4), recall=round(b, 4), f1=round(d, 4)) for c, a, b, d in zip(C, p, r, f)},
           test_confusion=confusion_matrix(yt, pred, labels=C).tolist(), classes=list(C))
json.dump(out, open(f"{R}/internal_eval.json", "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
