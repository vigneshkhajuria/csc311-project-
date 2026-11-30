"""Final Naive Bayes analysis on the shared pipeline: stats, stability, figures, and numpy-only export. Run from repo root after nb_tune.py."""
import json, sys, warnings, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from sklearn.model_selection import GroupKFold
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score, f1_score, log_loss
import nb_tune as T
from nb_tune import X, y, groups, FOLDS, CLASSES, score, make, encoded, DEFAULT, HP
from preprocessing import SurveyPreprocessor, PreprocessingConfig
warnings.filterwarnings("ignore")
R = sys.argv[1] if len(sys.argv) > 1 else "results/naive_bayes"; F = R + "/figs/"; os.makedirs(F, exist_ok=True)
best = json.load(open(R + "/best_per_variant.json")); trials = pd.read_csv(R + "/all_trials.csv")
BLUE, ORANGE, INK, GRID = "#2a78d6", "#eb6834", "#3a3a38", "#e3e2dd"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
                     "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
NAME = {"multinomial": "Multinomial NB", "complement": "Complement NB", "bernoulli": "Bernoulli NB", "gaussian": "Gaussian NB"}
fin = max(best, key=lambda k: (best[k]["f1"], best[k]["acc"])); B = best[fin]; cfg = B["config"]; hp = B["hp"]
print("FINAL VARIANT:", fin, cfg, B["hp_name"], hp)
out = {"final_variant": fin, "config": cfg, "hp_name": B["hp_name"], "hp": hp}

with threadpool_limits(limits=1):
    # ---- headline CV stats + OOF predictions on the team's folds ----
    s = score(fin, cfg, hp, want_oof=True)
    pred = np.empty(len(y), dtype=object); P = np.zeros((len(y), 3))
    for (tr, va), (p, pv) in zip(FOLDS, s["oof"]): pred[va] = p; P[va] = pv
    pr, rc, f1c, _ = precision_recall_fscore_support(y, pred, labels=CLASSES)
    out["cv"] = {k: s[k] for k in ("acc", "acc_sd", "f1", "f1_sd", "ll", "tr_f1", "fold_acc", "fold_f1", "n_features")}
    out["pooled_oof"] = dict(acc=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"), log_loss=log_loss(y, P, labels=CLASSES))
    out["per_class"] = {c: dict(precision=round(a, 4), recall=round(b, 4), f1=round(d, 4)) for c, a, b, d in zip(CLASSES, pr, rc, f1c)}
    cm = confusion_matrix(y, pred, labels=CLASSES); out["confusion"] = cm.tolist()
    # ---- all variants side by side (each at its own best config) ----
    out["variants"] = {k: {kk: best[k][kk] for kk in ("f1", "f1_sd", "acc", "acc_sd", "ll", "tr_f1", "hp_name", "hp", "n_features", "config")} for k in best}
    # ---- the untuned reference: Multinomial NB start config (what you'd get with the interface defaults) ----
    ref = trials[(trials.variant == "multinomial") & (trials.stage == "1-start")].sort_values("f1", ascending=False).iloc[0]
    out["reference_default_multinomial"] = dict(f1=ref.f1, acc=ref.acc, hp=ref.hp)
    # ---- stability: other (shuffled) grouped fold splits, NOT used for selection ----
    stab = []
    for seed in (1, 2, 3):
        fl = list(GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(y)), groups=groups))
        r = score(fin, cfg, hp, folds=fl, tag=f"s{seed}"); d = score("multinomial", T.START["multinomial"], 0.3, folds=fl, tag=f"s{seed}")
        stab.append(dict(seed=seed, final_acc=r["acc"], final_f1=r["f1"], default_multinomial_f1=d["f1"]))
    out["stability"] = stab
    # ---- alpha curve (train vs validation) at the final config ----
    name, grid = HP[fin]; curve = [(v, score(fin, cfg, v)) for v in grid]
    out["curve"] = [dict(hp=v, f1=c["f1"], f1_sd=c["f1_sd"], tr_f1=c["tr_f1"]) for v, c in curve]

# ---- decision log: effect of every single preprocessing change for the final variant (best smoothing per config) ----
t = trials[trials.variant == fin].copy(); t["cfgkey"] = t.config
g = t.sort_values("f1", ascending=False).groupby(["stage", "note", "cfgkey"]).head(1)
start_f1 = t[t.stage == "1-start"].f1.max()
dec = g[g.stage.str.startswith("2-pass1")][["note", "f1", "acc", "hp"]].copy(); dec["delta_vs_start"] = dec.f1 - start_f1
dec = dec.sort_values("delta_vs_start", ascending=False); dec.to_csv(R + "/decision_log_final_variant.csv", index=False)
out["start_f1_final_variant"] = float(start_f1)

# ---- figures ----
fig, ax = plt.subplots(figsize=(4.6, 2.3)); ks = list(NAME); x = np.arange(4)
v = [best[k]["f1"] * 100 for k in ks]; sd = [best[k]["f1_sd"] * 100 for k in ks]
ax.bar(x, v, yerr=sd, width=.55, color=[ORANGE if k == fin else BLUE for k in ks], error_kw=dict(lw=1, capsize=3, ecolor=INK))
for i, (a, b) in enumerate(zip(v, sd)): ax.text(i, a + b + .3, f"{a:.1f}", ha="center", fontsize=8)
ax.set_xticks(x, [NAME[k].replace(" ", "\n") for k in ks], fontsize=7); ax.set_ylim(80, 100); ax.set_ylabel("CV macro-F1 (%)"); ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(F + "variants.png", dpi=200); plt.close(fig)
fig, ax = plt.subplots(figsize=(3.4, 2.4)); xs = np.arange(len(curve)); a = [c["hp"] for c in out["curve"]]
ax.plot(xs, [c["tr_f1"] for c in out["curve"]], color=ORANGE, lw=1.6, marker="o", ms=3.5); ax.plot(xs, [c["f1"] for c in out["curve"]], color=BLUE, lw=1.6, marker="o", ms=3.5)
ax.fill_between(xs, [c["f1"] - c["f1_sd"] for c in out["curve"]], [c["f1"] + c["f1_sd"] for c in out["curve"]], color=BLUE, alpha=.12, lw=0)
ax.set_xticks(xs, [f"{q:g}" for q in a]); ax.set_xlabel(f"{B['hp_name']} ({NAME[fin]})"); ax.set_ylabel("Macro-F1"); ax.set_ylim(.8, 1.01)
ax.text(.03, .22, "Training", color=ORANGE, transform=ax.transAxes); ax.text(.03, .12, "Validation (CV, ±1 SD)", color=BLUE, transform=ax.transAxes)
fig.tight_layout(); fig.savefig(F + "smoothing_curve.png", dpi=200); plt.close(fig)
fig, ax = plt.subplots(figsize=(3.0, 2.5)); ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.1); ax.grid(False)
for i in range(3):
    for j in range(3): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() * .5 else INK, fontsize=9)
ax.set_xticks(range(3), CLASSES, rotation=20); ax.set_yticks(range(3), CLASSES); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
fig.tight_layout(); fig.savefig(F + "confusion.png", dpi=200); plt.close(fig)
d2 = dec[dec.note != "start config"].head(14)[::-1]
def _lab(n):
    nm, rest = n.split(": ", 1); rest = rest.strip("{}").replace("'", "")
    return rest if rest.startswith(nm) else f"{nm} ({rest})"
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.barh([_lab(n) for n in d2.note], d2.delta_vs_start * 100, color=[BLUE if q > 0 else "#9a9a95" for q in d2.delta_vs_start], height=.6)
ax.axvline(0, color=INK, lw=.8); ax.set_xlabel("Change in CV macro-F1 vs. start config (points)"); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(F + "preprocessing_effects.png", dpi=200); plt.close(fig)

# ---- export: encoder + NB parameters fit on ALL development rows; numpy-only prediction; parity check ----
enc = SurveyPreprocessor(PreprocessingConfig(**cfg)).fit(X); Xd = enc.transform(X)
model = make(fin, hp).fit(Xd, y); assert list(model.classes_) == list(CLASSES)
os.makedirs(R + "/export", exist_ok=True); enc.save(R + "/export/survey_params.npz")
arrs = dict(classes=np.array(CLASSES), kind=np.array(fin))
if fin in ("multinomial", "complement"): arrs.update(flp=model.feature_log_prob_, prior=model.class_log_prior_)
elif fin == "bernoulli": arrs.update(flp=model.feature_log_prob_, prior=model.class_log_prior_)
else: arrs.update(theta=model.theta_, var=model.var_, prior=np.log(model.class_prior_))
np.savez_compressed(R + "/export/nb_params.npz", **arrs)
out["export_bytes"] = {f: os.path.getsize(R + "/export/" + f) for f in os.listdir(R + "/export")}
json.dump(out, open(R + "/final_stats.json", "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ("final_variant", "config", "hp", "cv", "pooled_oof", "per_class", "confusion", "stability", "reference_default_multinomial", "export_bytes")}, indent=1, default=float))
print(dec.head(12).round(4).to_string())
