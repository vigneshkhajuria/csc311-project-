"""
CSC311 Project - Data Exploration

Plain-script version of the Data Exploration milestone (see docs/CSC311_Project_Instructions.pdf,
rubric section "Data Exploration", 2 marks). Run this directly (e.g. right-click > Run in
IntelliJ/PyCharm, or `python3 eda.py` from the repo root).

What it does:
  1. Reserves a student-level local test set and keeps it out of everything below.
  2. Audits every survey question for feature type, missingness, and format issues on the
     development set only.
  3. Produces three figures (saved to figures/, and shown on screen at the end).
  4. Works out an explicit parsing rule for the free-text ticket-price question.
  5. Prints a draft of the four Data Exploration paragraphs for report.pdf.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SEED = 42
TEST_FRAC = 0.2
DATA_FILE = "data/csc311_project_training_202609.csv"
FIGDIR = Path("figures")
FIGDIR.mkdir(exist_ok=True)

pd.set_option("display.max_colwidth", 120)


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
# 1. Load the data and reserve a local test set
# ---------------------------------------------------------------------------
# We split on student id, not on rows, so all three of a student's rows (one per sport) land in
# the same split -- otherwise the model could "see" a student's style in training and recognize it
# in the held-out rows, which would make the local test score overly optimistic. This uses the same
# numpy.random.default_rng + permutation pattern as project_baseline.py's split_by_student.
#
# Everything from Section 2 onward runs on the development set only. The reserved test rows are
# not inspected, plotted, or used to make any preprocessing decision in this script.

section("1. Load data and reserve a local test set")

RAW = pd.read_csv(DATA_FILE)

SHORT_NAMES = ["id", "ease", "likert_strategy", "likert_injury", "likert_individual",
               "venue", "season", "music", "food", "colour", "song", "feeling", "price", "label"]
assert len(RAW.columns) == len(SHORT_NAMES), "column count changed - check the CSV header"
ORIGINAL_QUESTIONS = dict(zip(SHORT_NAMES, RAW.columns))

df = RAW.copy()
df.columns = SHORT_NAMES

for short, original in ORIGINAL_QUESTIONS.items():
    print(f"{short:18s} <- {original[:90]}")


def split_ids(ids, test_frac=TEST_FRAC, seed=SEED):
    """Student-level split: all rows from one id stay on the same side."""
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(ids)
    n_test = int(round(len(shuffled) * test_frac))
    return set(shuffled[n_test:]), set(shuffled[:n_test])  # dev_ids, test_ids


dev_ids, test_ids = split_ids(df["id"].unique())
dev = df[df["id"].isin(dev_ids)].copy()
test = df[df["id"].isin(test_ids)].copy()

print(f"\nseed={SEED}, test_frac={TEST_FRAC}")
print(f"students: total={df['id'].nunique()}, dev={len(dev_ids)}, test={len(test_ids)}")
print(f"rows:     total={len(df)}, dev={len(dev)}, test={len(test)}")
print("\nclass balance, dev set:")
print(dev["label"].value_counts())
print("\nclass balance, local test set (reserved, not explored further):")
print(test["label"].value_counts())
print(
    "\nThe dataset is one response per student for each of the three sports, so it is perfectly "
    "balanced by construction. Class balance is verified here rather than assumed, in case the "
    "split happened to drop a student unevenly."
)

# ---------------------------------------------------------------------------
# 2. Audit every survey question
# ---------------------------------------------------------------------------
section("2. Audit every survey question (dev set only)")

QUESTION_INFO = [
    ("ease",              "Ease to learn (0-10)",        "numeric",
     "2 of 689 valid answers are decimals (e.g. 3.5, 7.5); none out of [0,10]; all parse cleanly.",
     "Keep as a numeric feature (including decimals); impute blanks with the training-fold median."),
    ("likert_strategy",   "Likert: strategy/planning",    "ordinal (5 levels)",
     "Exactly the 5 expected levels appear; no stray spellings.",
     "Map to 1-5 (strongly disagree..strongly agree); impute blanks with the training-fold mode."),
    ("likert_injury",     "Likert: injury risk",          "ordinal (5 levels)",
     "Exactly the 5 expected levels appear; no stray spellings.",
     "Map to 1-5; impute blanks with the training-fold mode."),
    ("likert_individual", "Likert: individual brilliance", "ordinal (5 levels)",
     "Exactly the 5 expected levels appear; no stray spellings.",
     "Map to 1-5; impute blanks with the training-fold mode."),
    ("venue",             "Venue",                        "multi-select (closed options)",
     "Fixed checkbox vocabulary; comma-separated; no spelling/whitespace variants observed.",
     "Multi-hot encode one column per option."),
    ("season",            "Season",                       "multi-select (closed options)",
     "Fixed checkbox vocabulary; comma-separated; no spelling/whitespace variants observed.",
     "Multi-hot encode one column per option."),
    ("music",             "Music genre",                  "multi-select (closed options)",
     "Fixed checkbox vocabulary; comma-separated; no spelling/whitespace variants observed.",
     "Multi-hot encode one column per option."),
    ("food",              "Food/drink",                   "free text",
     "653 distinct dev responses; comma-separated item lists, inconsistent ordering/casing.",
     "Lowercase and split on commas; represent with word-presence / n-gram features."),
    ("colour",            "Colour",                       "free text (near closed set)",
     "Same colour written as 'White' / ' white' / 'white.'; some multi-colour answers "
     "('black and white' vs 'blue, white').",
     "Lowercase, strip punctuation/whitespace, split multi-colour answers; one-hot the normalized "
     "colour(s); rare colours -> 'other'."),
    ("song",              "Song",                         "free text",
     "Highest missingness of all fields; very high cardinality; a few placeholder answers like "
     "'[a competition]' instead of a song title.",
     "Keep a missing-indicator; represent present values with word/character n-grams rather than "
     "exact-match categories."),
    ("feeling",           "Feeling while watching",       "free text (short phrases)",
     "Same feeling written with different casing/inflection ('Excited' / 'excited' / 'Exciting' / "
     "'Energized').",
     "Lowercase and split on commas/'and'; represent with word-presence features over the most "
     "common terms."),
    ("price",             "Willingness to pay",           "free text / numeric",
     "Mixes plain numbers, '$', thousands commas, 'CAD'/'USD'/'dollar(s)' suffixes, explicit "
     "ranges ('$200-$300'), qualitative non-numeric answers ('very willing', 'Zero'), and one "
     "non-English response.",
     "Apply an explicit regex parsing rule (see Section 6); keep plausible high values; treat "
     "truly ambiguous text as missing."),
]

audit = pd.DataFrame(
    QUESTION_INFO, columns=["col", "question", "feature_type", "issues_observed", "proposed_handling"]
)
n_dev = len(dev)
audit["missing_n"] = [dev[c].isna().sum() for c in audit["col"]]
audit["missing_pct"] = (100 * audit["missing_n"] / n_dev).round(1)
audit = audit.drop(columns="col").sort_values("missing_pct", ascending=False).reset_index(drop=True)

print(audit[["question", "feature_type", "missing_n", "missing_pct"]].to_string(index=False))
print("\nFull audit table (with issues/handling) is in the `audit` DataFrame; export it if needed:")
print('  audit.to_csv("figures/audit_table.csv", index=False)')
audit.to_csv(FIGDIR / "audit_table.csv", index=False)

# ---------------------------------------------------------------------------
# 3. Figure 1 - missing answers by question
# ---------------------------------------------------------------------------
section("3. Figure 1: missing answers by question")

fig1, ax = plt.subplots(figsize=(7, 4.5))
plot_df = audit.sort_values("missing_pct")
ax.barh(plot_df["question"], plot_df["missing_pct"], color="#4C72B0")
ax.set_xlabel(f"Missing (%) on development set (n={n_dev} rows)")
ax.set_title("Figure 1: Missing answers by question (dev set)")
for i, v in enumerate(plot_df["missing_pct"]):
    ax.text(v + 0.3, i, f"{v}%", va="center", fontsize=8)
fig1.tight_layout()
fig1.savefig(FIGDIR / "fig1_missing_by_question.png", dpi=150)

print(
    "Finding: missingness differed sharply across questions, from 1.0% up to 9.5%. The 'song' "
    "question had by far the highest missing rate (9.5%, vs. 3.3% for the next-highest field, "
    "food/drink). This motivated treating song as a sparse optional text feature with an explicit "
    "missing-indicator rather than imputing a placeholder value, since nearly 1 in 10 dev "
    "respondents skipped it entirely."
)

# ---------------------------------------------------------------------------
# 4. Figure 2 - structured answers by sport
# ---------------------------------------------------------------------------
section("4. Figure 2: structured answers by sport")

sports = ["Soccer", "Baseball", "Basketball"]
colors = {"Soccer": "#4C72B0", "Baseball": "#DD8452", "Basketball": "#55A868"}
LIKERT_MAP = {"Strongly disagree": 1, "Disagree": 2, "Neutral": 3, "Agree": 4, "Strongly agree": 5}
SEASONS = ["Winter", "Spring", "Summer", "Fall"]

fig2, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# A: ease rating by sport
ease_num = pd.to_numeric(dev["ease"], errors="coerce")
data = [ease_num[dev["label"] == s].dropna() for s in sports]
bp = axes[0].boxplot(data, tick_labels=sports, patch_artist=True)
for patch, s in zip(bp["boxes"], sports):
    patch.set_facecolor(colors[s])
axes[0].set_title("A. Ease rating by sport")
axes[0].set_ylabel("Ease (0-10)")

# B: mean Likert score by sport, one group of bars per question
likert_cols = ["likert_strategy", "likert_injury", "likert_individual"]
likert_short = ["Strategy", "Injury risk", "Individual brilliance"]
means = {s: [dev.loc[dev["label"] == s, c].map(LIKERT_MAP).mean() for c in likert_cols] for s in sports}
x = np.arange(len(likert_cols))
width = 0.25
for i, s in enumerate(sports):
    axes[1].bar(x + (i - 1) * width, means[s], width, label=s, color=colors[s])
axes[1].set_xticks(x)
axes[1].set_xticklabels(likert_short, fontsize=8)
axes[1].set_ylim(1, 5)
axes[1].set_ylabel("Mean Likert (1=strongly disagree .. 5=strongly agree)")
axes[1].set_title("B. Likert agreement by sport")
axes[1].legend(fontsize=7)

# C: season selection rate by sport (normalized by respondents who answered)
rates = {}
for s in sports:
    sub = dev[dev["label"] == s]
    answered = sub["season"].notna()
    n_ans = answered.sum()
    split_seasons = sub.loc[answered, "season"].str.split(",")
    rates[s] = [100 * split_seasons.apply(lambda lst, season=season: season in lst).sum() / n_ans
                for season in SEASONS]
x = np.arange(len(SEASONS))
for i, s in enumerate(sports):
    axes[2].bar(x + (i - 1) * width, rates[s], width, label=s, color=colors[s])
axes[2].set_xticks(x)
axes[2].set_xticklabels(SEASONS, fontsize=8)
axes[2].set_ylabel("% of respondents selecting season")
axes[2].set_title("C. Season selection rate by sport")
axes[2].legend(fontsize=7)

fig2.tight_layout()
fig2.savefig(FIGDIR / "fig2_structured_by_sport.png", dpi=150)

print("Ease rating medians:", {s: ease_num[dev["label"] == s].median() for s in sports})
print("Likert means:", means)
print("Season rates:", rates)
print(
    "\nFindings (one per panel):\n"
    "- Ease rating differed across sports by about 3 points on the 0-10 scale: the median was 7 "
    "for soccer and 6 for basketball but only 4 for baseball. This motivated keeping ease as a "
    "plain numeric feature rather than bucketing it.\n"
    "- Injury-risk agreement differed across sports by about 1 point on the 1-5 scale: baseball "
    "averaged 2.84 versus 3.79 for soccer and basketball. This motivated an ordered 1-5 encoding "
    "of the Likert items rather than one-hot, so this gap is preserved as a single numeric feature.\n"
    "- Winter season selection differed across sports by about 52 percentage points: 58.5% of "
    "basketball respondents selected winter versus only ~6% for soccer/baseball, while summer was "
    "selected by 90%+ of respondents in every sport. This motivated multi-hot encoding the season "
    "field rather than collapsing it to a single most-common season."
)

# ---------------------------------------------------------------------------
# 5. Figure 3 - free-text differences by sport (feeling while watching)
# ---------------------------------------------------------------------------
section("5. Figure 3: free-text differences by sport (feeling)")


def normalize_feeling(s):
    if pd.isna(s):
        return []
    s = re.sub(r"[^a-z,\s]", " ", s.lower())
    parts = re.split(r"[,/]| and ", s)
    return [p.strip() for p in parts if p.strip()]


dev["feeling_terms"] = dev["feeling"].apply(normalize_feeling)
print("Most common feeling terms overall (dev set):")
print(dev["feeling_terms"].explode().dropna().value_counts().head(12))

CANDIDATE_TERMS = ["excited", "bored", "tense", "nervous", "happy", "relaxed",
                   "anxious", "neutral", "amazed", "energetic", "intense"]
term_rates = {}
for s in sports:
    sub = dev[dev["label"] == s]
    answered = sub["feeling"].notna()
    n_ans = answered.sum()
    term_rates[s] = [
        100 * sub.loc[answered, "feeling_terms"].apply(
            lambda lst, term=term: any(term in t for t in lst)
        ).sum() / n_ans
        for term in CANDIDATE_TERMS
    ]

fig3, ax3 = plt.subplots(figsize=(9, 4.5))
x = np.arange(len(CANDIDATE_TERMS))
width = 0.25
for i, s in enumerate(sports):
    ax3.bar(x + (i - 1) * width, term_rates[s], width, label=s, color=colors[s])
ax3.set_xticks(x)
ax3.set_xticklabels(CANDIDATE_TERMS, rotation=30, ha="right")
ax3.set_ylabel("% of respondents mentioning term")
ax3.set_title("Figure 3: Feeling-word mentions by sport (dev set)")
ax3.legend()
fig3.tight_layout()
fig3.savefig(FIGDIR / "fig3_feeling_terms_by_sport.png", dpi=150)

print(
    "\nFinding: 'excited' appeared in 42.4% of soccer responses and 37.1% of basketball responses "
    "about the feeling while watching, but only 8.8% of baseball responses. Conversely, 'bored' "
    "appeared in 26.8% of baseball responses versus under 10% for soccer and basketball. This "
    "motivated representing feeling (and, similarly, food/drink) with word-presence/n-gram "
    "features rather than dropping these free-text fields. One clear overlap: 'neutral' appears at "
    "similarly low rates for baseball (5.7%) and basketball (4.0%), showing this field alone will "
    "not cleanly separate every pair of sports."
)

# ---------------------------------------------------------------------------
# 6. Ticket-price parsing rule
# ---------------------------------------------------------------------------
section("6. Ticket-price parsing rule")

print(
    "Raw answers mix plain numbers, currency symbols, thousands separators, CAD/USD/dollar(s) "
    "suffixes, explicit ranges, purely qualitative text ('very willing', 'Zero'), and even one "
    "non-English response. We apply one explicit, auditable rule:\n"
    "  1. Blank cell -> missing.\n"
    "  2. Extract digit sequences (commas allowed, e.g. 1,000) with a regex.\n"
    "  3. No digits found: map a short list of zero-equivalent phrases (zero, none, nothing, "
    "unwilling, not willing, ...) to 0; otherwise mark ambiguous -> missing.\n"
    "  4. Two numbers joined by a dash (e.g. $200-$300) -> average them as a range.\n"
    "  5. Otherwise take the first number found (handles $1,000, 400 CAD, 100$, and full "
    "sentences such as 'I would pay at most $200').\n"
    "Large parsed values (e.g. $10,000) are kept rather than discarded as errors, since nothing "
    "in the data indicates they are typos and respondents often explained the amount."
)

NUM_RE = re.compile(r"(\d[\d,]*\.?\d*)")
ZERO_PHRASES = ["zero", "none", "nothing", "not willing", "unwilling", "no i don",
                "not much", "not interested", "wouldnt pay", "wouldn't pay", "would not pay"]


def parse_price(raw):
    if pd.isna(raw):
        return np.nan, "missing"
    s = str(raw).strip()
    low = s.lower()
    nums = NUM_RE.findall(s)
    if not nums:
        if any(p in low for p in ZERO_PHRASES):
            return 0.0, "zero_phrase"
        return np.nan, "ambiguous_no_number"
    vals = [float(n.replace(",", "")) for n in nums]
    if len(vals) >= 2 and re.search(r"\d\s*[-–]\s*\$?\d", s):
        return (vals[0] + vals[1]) / 2, "range_averaged"
    return vals[0], "direct_or_first_number"


parsed = dev["price"].apply(parse_price)
dev["price_clean"] = [p[0] for p in parsed]
dev["price_rule"] = [p[1] for p in parsed]

print("\nRows handled by each rule:")
print(dev["price_rule"].value_counts())
print("\nParsed price summary statistics:")
print(dev["price_clean"].describe())
print("\nMedian willingness to pay by sport:")
print(dev.groupby("label")["price_clean"].median())
print("\nLargest parsed values (kept as plausible, not treated as errors):")
print(dev.nlargest(5, "price_clean")[["price", "price_clean"]].to_string(index=False))
print("\nExamples treated as ambiguous -> missing:")
for ex in dev.loc[dev["price_rule"] == "ambiguous_no_number", "price"].head(5):
    print(" -", ex[:80])

print(
    "\nFinding: only 86.8% (604/696) of dev ticket-price answers were a plain number. 5.0% used "
    "an explicit range (averaged), 3.6% used a zero-equivalent phrase (mapped to 0), 3.3% were "
    "genuinely ambiguous text with no extractable amount and were left missing, and 1.3% were "
    "blank. After parsing, the median willingness to pay differed clearly by sport: $200 for "
    "soccer, $150 for basketball, and only $51.25 for baseball -- consistent with the lower "
    "excitement / higher boredom signal seen in Figure 3."
)

# ---------------------------------------------------------------------------
# 7. Draft write-up for report.pdf (Data Exploration section)
# ---------------------------------------------------------------------------
section("7. Draft write-up for report.pdf (Data Exploration section)")

print("""
Data and distributions. The training data consists of 290 students, each answering the survey
once for each of the three sports (Soccer, Baseball, Basketball), for 870 rows total and a
perfectly balanced 290/290/290 class split. We reserved 58 students (174 rows, 20%) as a local test
set using a seeded, student-grouped split (seed 42) so that no student's rows are split across
train and test, leaving 232 students (696 rows) for exploration and model development. Feature
types are mixed: one numeric 0-10 rating (ease to learn), three 5-level ordinal Likert items, three
closed-vocabulary multi-select questions (venue, season, music), four free-text questions
(food/drink, colour, song, feeling), and one quasi-numeric free-text question (willingness to pay).
The clearest patterns from our figures: baseball is rated meaningfully harder to pick up (median
ease 4 vs. 6-7), basketball is strongly associated with winter play (58.5% vs. ~6%), and viewers
describe soccer/basketball as "excited" far more often than baseball, which is instead described as
"bored" roughly 3x as often.

Data quality. Missingness on the dev set ranges from 1.0% to 9.5% per question (highest for song;
Figure 1), with the three Likert items, ease rating, and multi-select questions all missing in the
same ~1% of rows (likely rows abandoned partway through the survey). Colour contains case and
punctuation inconsistencies (e.g. "White" / " white" / "blue."). Willingness to pay is the least
structured field: raw answers mix currency symbols, thousands separators, CAD/USD suffixes,
explicit ranges, purely qualitative phrases, and one non-English response. We handled missing
structured answers with training-fold median/mode imputation, normalized colour text (lowercasing,
stripping punctuation, splitting multi-colour answers), and applied an explicit, documented
regex-plus-rules parser to willingness to pay (Section 6), which recovered a usable number for
95.4% of dev responses and left the remaining 4.6% as missing rather than guessing.

Preprocessing. We keep the ease rating as a raw numeric feature since its scale already separates
the sports (Figure 2A). The three Likert items are mapped to an ordered 1-5 encoding (rather than
one-hot) because the agreement scale itself is informative (Figure 2B) and one-hot encoding would
discard that order. Venue, season, and music are multi-hot encoded directly, since they come from a
fixed checkbox vocabulary with no normalization needed beyond splitting on commas -- and collapsing
a multi-select field to its mode would lose sport-specific signal, as shown by the season feature
(Figure 2C). Free-text fields (food/drink, colour, song, feeling) are represented with
word-presence/n-gram features after lowercasing and light normalization, because Figure 3 shows the
vocabulary itself differs meaningfully by sport. Willingness to pay becomes a numeric feature via
the explicit parsing rule in Section 6, paired with a missing-value indicator for the unparseable
cases. Any learned preprocessing parameters -- imputation medians/modes, scaling statistics, and
text vocabularies -- will be fit on each training fold only, never on the combined dev+test data or
on the local test set itself.

Test isolation. The 58-student (174-row) local test set was set aside immediately after loading the
raw CSV, using a fixed seed (42) and a student-level group split, before any of the counts, tables,
or figures above were computed. Every table and figure in this script -- the missingness audit,
Figures 1-3, and the price-parsing statistics -- was computed on the 232-student (696-row)
development set only; the reserved rows were never loaded into any of those computations. The local
test set will be evaluated exactly once, after model selection is finalized on the development set
(via a further train/validation split or cross-validation in the Methodology stage).
""")

print(f"\nSaved figures and the audit table to: {FIGDIR.resolve()}")
print("Close the figure windows to end the script (or comment out plt.show() to skip display).")
plt.show()
