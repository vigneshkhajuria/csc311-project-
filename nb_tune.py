"""
Naive Bayes on the team's shared preprocessing interface (data_split.py + preprocessing.py).

Run from the repository root:   python nb_tune.py   (writes results/naive_bayes/)
Protocol (same as the shared pipeline):
  * development rows only (696 rows / 232 respondents); the reserved respondents are NEVER touched
  * the team's grouped_cv(groups) folds (5-fold GroupKFold); encoder re-fit on the training part of every fold
  * model selection metric: mean validation macro-F1 (accuracy as tie-break); a change must STRICTLY improve to be kept
"""
import json, sys, time, warnings, itertools
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.naive_bayes import MultinomialNB, ComplementNB, BernoulliNB, GaussianNB
from sklearn.metrics import accuracy_score, f1_score, log_loss, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from data_split import development_data, grouped_cv, separate_xy_groups
from preprocessing import SurveyPreprocessor, PreprocessingConfig
warnings.filterwarnings("ignore")
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/naive_bayes"

X, y, groups = separate_xy_groups(development_data())
FOLDS = list(grouped_cv(groups))
CLASSES = np.array(sorted(set(y)))

DEFAULT = dict(likert="ordinal", text_weight="binary", word_ngrams=1, song_chars=False, min_df=3, max_terms=150,
               colour="palette", price="log", missing_indicators=True, scale_numeric=True, min_option_fraction=0.0)
OPTIONS = [  # (name, list of alternatives as dict-updates), tried one at a time
    ("scale_numeric", [dict(scale_numeric=False), dict(scale_numeric=True)]),
    ("likert", [dict(likert="ordinal"), dict(likert="onehot")]),
    ("price", [dict(price="log"), dict(price="clip"), dict(price="raw")]),
    ("missing_indicators", [dict(missing_indicators=True), dict(missing_indicators=False)]),
    ("min_option_fraction", [dict(min_option_fraction=0.0), dict(min_option_fraction=0.05)]),
    ("colour", [dict(colour="palette"), dict(colour="text")]),
    ("text_weight", [dict(text_weight="binary"), dict(text_weight="count"), dict(text_weight="tfidf")]),
    ("word_ngrams", [dict(word_ngrams=1), dict(word_ngrams=2)]),
    ("vocabulary", [dict(min_df=3, max_terms=150), dict(min_df=5, max_terms=75), dict(min_df=2, max_terms=300), dict(min_df=3, max_terms=75)]),
    ("song_chars", [dict(song_chars=False), dict(song_chars=True)]),
]
ALPHAS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
HP = {"multinomial": ("alpha", ALPHAS), "complement": ("alpha", ALPHAS), "bernoulli": ("alpha", ALPHAS),
      "gaussian": ("var_smoothing", [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1, 1.0])}
START = {"multinomial": dict(DEFAULT, scale_numeric=False), "complement": dict(DEFAULT, scale_numeric=False),
         "bernoulli": dict(DEFAULT), "gaussian": dict(DEFAULT)}

def make(kind, v):
    return {"multinomial": lambda: MultinomialNB(alpha=v), "complement": lambda: ComplementNB(alpha=v),
            "bernoulli": lambda: BernoulliNB(alpha=v, binarize=0.0), "gaussian": lambda: GaussianNB(var_smoothing=v)}[kind]()

_ENC = {}
def encoded(cfg, folds=None, tag="main"):
    key = (tag, json.dumps(cfg, sort_keys=True))
    if key not in _ENC:
        out = []
        for tr, va in (folds or FOLDS):
            enc = SurveyPreprocessor(PreprocessingConfig(**cfg)).fit(X.iloc[tr])
            out.append((enc.transform(X.iloc[tr]), y[tr], enc.transform(X.iloc[va]), y[va]))
        _ENC[key] = out
    return _ENC[key]

def score(kind, cfg, hp_value, folds=None, tag="main", want_oof=False):
    """Mean grouped-CV metrics for one (variant, encoder config, hyper-parameter). None if the variant can't take the features."""
    data = encoded(cfg, folds, tag)
    if kind in ("multinomial", "complement") and min(d[0].min() for d in data) < 0:
        return None                                   # these two need non-negative features
    rows, oof = [], []
    for Xtr, ytr, Xva, yva in data:
        m = make(kind, hp_value).fit(Xtr, ytr)
        pv = m.predict_proba(Xva); pred = m.classes_[pv.argmax(1)]
        pv = np.clip(pv, 1e-6, 1); pv /= pv.sum(1, keepdims=True)
        rows.append(dict(acc=accuracy_score(yva, pred), f1=f1_score(yva, pred, average="macro"), ll=log_loss(yva, pv, labels=m.classes_),
                         tr_f1=f1_score(ytr, m.predict(Xtr), average="macro")))
        oof.append((pred, pv))
    r = pd.DataFrame(rows)
    res = dict(acc=r.acc.mean(), acc_sd=r.acc.std(), f1=r.f1.mean(), f1_sd=r.f1.std(), ll=r.ll.mean(), tr_f1=r.tr_f1.mean(), fold_f1=r.f1.round(4).tolist(), fold_acc=r.acc.round(4).tolist(), n_features=data[0][0].shape[1])
    if want_oof: res["oof"] = oof
    return res

def best_hp(kind, cfg, log, stage, note):
    name, grid = HP[kind]; best = None
    for v in grid:
        s = score(kind, cfg, v)
        if s is None: return None
        log.append(dict(variant=kind, stage=stage, note=note, config=json.dumps(cfg, sort_keys=True), hp_name=name, hp=v, **{k: s[k] for k in s if k != "oof"}))
        if best is None or (s["f1"], s["acc"]) > (best[1]["f1"], best[1]["acc"]): best = (v, s)
    return best

if __name__ == "__main__":
    import os; os.makedirs(OUT, exist_ok=True)
    t0 = time.time(); log = []; final = {}
    with threadpool_limits(limits=1):
        for kind in HP:
            cfg = dict(START[kind]); hp, cur = best_hp(kind, cfg, log, "1-start", "start config")
            print(f"[{kind}] start: F1={cur['f1']:.4f} acc={cur['acc']:.4f} hp={hp}", flush=True)
            for p in (1, 2):                                    # two passes of one-at-a-time changes
                changed = False
                for name, alts in OPTIONS:
                    for alt in alts:
                        cand = dict(cfg, **alt)
                        if cand == cfg: continue
                        r = best_hp(kind, cand, log, f"2-pass{p}", f"{name}: {alt}")
                        if r is None: continue                  # incompatible with this NB variant
                        if (r[1]["f1"], r[1]["acc"]) > (cur["f1"] + 1e-9, -1):   # strict F1 improvement only
                            cfg, hp, cur, changed = cand, r[0], r[1], True
                            print(f"   pass{p} KEEP {name}: {alt} -> F1={cur['f1']:.4f} acc={cur['acc']:.4f} hp={hp}", flush=True)
                if not changed: break
            final[kind] = dict(config=cfg, hp_name=HP[kind][0], hp=hp, **{k: cur[k] for k in cur})
            print(f"[{kind}] FINAL: F1={cur['f1']:.4f} ± {cur['f1_sd']:.4f}  acc={cur['acc']:.4f}  hp={hp}  [{time.time()-t0:.0f}s]", flush=True)
    pd.DataFrame(log).to_csv(f"{OUT}/all_trials.csv", index=False)
    json.dump(final, open(f"{OUT}/best_per_variant.json", "w"), indent=1, default=float)
    print("done", round(time.time() - t0), "s;", len(log), "trials")
