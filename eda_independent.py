"""Generate development-only survey tables and plots without displaying raw rows."""
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score

from data_split import LABELS, load_training_data, respondent_split, separate_xy_groups
from preprocessing import (
    FEATURE_COLUMNS, MULTI, NUMERIC, TEXT, is_missing, multi_select, normalize,
    numeric_value, parse_price, words,
)


def table(frame, digits=3):
    """Print a compact Markdown table including the index."""
    frame = frame.round(digits).astype(object).where(frame.notna(), "—")
    headers = [frame.index.name or "Measure", *map(str, frame.columns)]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in frame.itertuples():
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def numeric_audit(raw, labels):
    numeric = pd.DataFrame({field: raw[field].map(lambda value: numeric_value(field, value))
                            for field in NUMERIC})
    summary = numeric.describe().T[["count", "min", "25%", "50%", "75%", "max", "mean", "std"]]
    summary["skew"] = numeric.skew()
    iqr = summary["75%"] - summary["25%"]
    summary["Tukey outliers"] = (
        numeric.lt(summary["25%"] - 1.5 * iqr) | numeric.gt(summary["75%"] + 1.5 * iqr)
    ).sum()
    print("## Numeric and ordinal distributions\n")
    table(summary)
    print("Class-conditional medians and means for observed values.\n")
    for statistic in ("median", "mean"):
        table(numeric.groupby(labels).agg(statistic).T)
    print("Likert level counts among observed answers, ordered from strongly disagree (1) "
          "to strongly agree (5).\n")
    table(numeric[["strategy", "injury", "individual"]].apply(pd.Series.value_counts).sort_index().T)
    print("Pearson and Spearman correlations on pairwise available values.\n")
    for method in ("pearson", "spearman"):
        print(f"**{method.title()}**\n")
        table(numeric.corr(method=method))
    signal = {}
    for field, series in numeric.items():
        valid = series.notna()
        observed = series[valid]
        if field == "price":
            observed = np.log1p(observed)
        bins = pd.qcut(observed, q=5, duplicates="drop") if field in ("ease", "price") else observed
        by_class = observed.groupby(labels[valid])
        pooled = np.sqrt(by_class.var().mean())
        signal[field] = [mutual_info_score(labels[valid], pd.factorize(bins)[0]),
                         (by_class.mean().max() - by_class.mean().min()) / pooled]
    print("Exploratory signal among observed answers. MI uses quintile bins for ease and "
          "log1p(price), and the original levels for Likert. The standardized class gap is "
          "the range of class means divided by the square root of mean within-class variance.\n")
    table(pd.DataFrame.from_dict(signal, orient="index", columns=["MI (nats)", "Standardized gap"]))
    return numeric


def selection_audit(raw, labels):
    print("## Checkbox vocabulary and selection rates\n")
    print("Rates include blank responses in the denominator.\n")
    for field in MULTI:
        options = raw[field].map(multi_select)
        vocab = sorted({option for row in options for option in row})
        indicators = pd.DataFrame({option: options.map(lambda row: option in row) for option in vocab})
        rates = indicators.groupby(labels).mean().T
        rates.insert(0, "Count", indicators.sum())
        rates["Overall"] = indicators.mean()
        rates["MI (nats)"] = [mutual_info_score(labels, indicators[c]) for c in indicators]
        print(f"### {field.title()}\n")
        table(rates)
        redundant = [(a, b) for i, a in enumerate(vocab) for b in vocab[i + 1:]
                     if indicators[a].equals(indicators[b])
                     or indicators[a].equals(~indicators[b])]
        unusual = raw[field].str.contains(r";|,\s|\s,", regex=True).sum()
        print(f"Separator variants {unusual}. Exact duplicate or complementary pairs "
              f"{len(redundant)}. Options outside 5–95% prevalence "
              f"{((rates['Overall'] < .05) | (rates['Overall'] > .95)).sum()}.\n")


def text_audit(raw, labels, absent):
    print("## Free-text profiles\n")
    print("Document frequencies use normalized terms. Public tables show terms occurring "
          "in at least ten development responses. Class rates use all class rows.\n")
    for field in TEXT:
        available = raw[field][~absent[field]]
        tokenized = available.map(lambda value: words(field, value))
        lengths = tokenized.map(len)
        print(f"### {field.title()}\n")
        summary = {}
        for n in (1, 2):
            documents = tokenized.map(lambda row: set(row) if n == 1 else
                                      {f"{a} {b}" for a, b in zip(row, row[1:])})
            freq = Counter(term for row in documents for term in row)
            summary[f"{n}-gram vocabulary"] = len(freq)
            summary[f"{n}-grams in one response"] = sum(count == 1 for count in freq.values())
            common = {term for term, count in sorted(freq.items(), key=lambda item: (-item[1], item[0]))[:6] if count >= 10}
            rates = {}
            for term, count in freq.items():
                if count >= 10:
                    hit = documents.map(lambda row: term in row).reindex(raw.index, fill_value=False)
                    rates[term] = [count, *(hit[labels == label].mean() for label in LABELS),
                                   mutual_info_score(labels, hit)]
            rates = pd.DataFrame.from_dict(rates, orient="index", columns=["Count", *LABELS, "MI (nats)"])
            top = set(rates.sort_index().nlargest(5, "MI (nats)").index) | common
            print(f"**Frequent or class-associated {n}-grams**\n")
            table(rates.loc[sorted(top)].sort_values("MI (nats)", ascending=False, kind="stable"))
        summary.update({"Distinct raw answers": available.nunique(),
                        "Distinct normalized answers": available.map(normalize).nunique(),
                        "Mean tokens": lengths.mean(), "Median tokens": lengths.median(),
                        "90th percentile tokens": lengths.quantile(.9), "Max tokens": lengths.max(),
                        "Comma/slash responses": available.str.contains("[,/]").sum()})
        table(pd.Series(summary, name="Value").to_frame())


def plot(numeric, missing, labels, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    for ax, field in zip(axes[:2], ["ease", "price"]):
        values = numeric[field]
        if field == "price":
            values = np.log1p(values)
        ax.boxplot([values[labels == label].dropna() for label in LABELS], showfliers=False)
        ax.set_xticks(range(1, 4), LABELS, rotation=20)
        ax.set_ylabel("Ease rating" if field == "ease" else "log(1 + nominal price)")
    rates = missing.groupby(labels).mean().T * 100
    heatmap = axes[2].imshow(rates, aspect="auto", cmap="Blues")
    axes[2].set_yticks(range(len(rates)), rates.index)
    axes[2].set_xticks(range(len(LABELS)), LABELS, rotation=20)
    fig.colorbar(heatmap, ax=axes[2], label="% missing")
    fig.savefig(out / "development_distributions.png", dpi=130)
    plt.close(fig)


def main():
    all_data = load_training_data()
    dev, reserved = respondent_split(all_data)
    X, labels, _ = separate_xy_groups(all_data.iloc[dev].reset_index(drop=True))
    raw = X.rename(columns={col: field for field, col in FEATURE_COLUMNS.items()})
    absent = pd.DataFrame({field: raw[field].map(lambda value: is_missing(field, value))
                           for field in raw})
    print("# Independent development data exploration\n")
    print(f"The source has {len(all_data)} rows, {all_data.id.nunique()} respondents and "
          f"{len(FEATURE_COLUMNS)} questions plus ID and label. Each respondent has exactly "
          f"one row per sport. The canonical split gives {len(dev)} development rows "
          f"and {len(reserved)} reserved rows.\n")
    print("All feature analysis below uses development data. Fold training subsequently "
          "learns vocabulary, screening thresholds, imputation and scaling.\n")
    table(pd.Series(labels).value_counts().sort_index().to_frame("Development rows"))
    print(f"Exact duplicate development rows including ID and label "
          f"{all_data.iloc[dev].duplicated().sum()}. Repeated question-only rows after the "
          f"first occurrence {raw.duplicated().sum()}. Any normalized missing marker "
          f"{absent.any(axis=1).sum()}. Entirely blank rows {raw.eq('').all(axis=1).sum()}. "
          f"Entirely missing after normalization {absent.all(axis=1).sum()}.\n")
    print("## Missingness by question and class\n")
    missing = absent.groupby(labels).sum().T
    missing.insert(0, "Blank", raw.apply(lambda col: col.str.strip().eq('').sum()))
    missing.insert(1, "Markers", absent.sum() - missing["Blank"])
    missing["Total"] = absent.sum()
    missing["MI (nats)"] = [mutual_info_score(labels, absent[field]) for field in absent]
    table(missing)
    print("Question types in source order are 0–10 numeric ease, three ordinal Likert "
          "items, three checkbox questions, four free-text questions and quasi-numeric price. "
          "Missingness here refers to absence or an explicit field-specific marker. "
          "Unparseable prices are tabulated separately.\n")
    markers = Counter(normalize(value).rstrip(".!?") for field in raw
                      for value in raw.loc[absent[field] & raw[field].str.strip().ne(""), field])
    print("Nonblank marker categories with at least three occurrences. These are counts "
          "across cells where the value was treated as missing.\n")
    table(pd.Series({key: count for key, count in sorted(markers.items()) if count >= 3},
                    name="Count").to_frame())
    numeric = numeric_audit(raw, labels)
    print("Raw ease responses within range with a fractional value "
          f"{numeric['ease'].dropna().mod(1).ne(0).sum()}. Nonblank invalid ease/Likert responses "
          f"{(numeric[list(NUMERIC[:-1])].isna() & ~absent[list(NUMERIC[:-1])]).sum().sum()}.\n")
    selection_audit(raw, labels)
    text_audit(raw, labels, absent)
    print("## Ticket-price parser audit\n")
    parsed = raw["price"].map(parse_price)
    rules = parsed.map(lambda result: result[1])
    table(pd.crosstab(rules, labels).reindex(columns=LABELS).assign(Total=rules.value_counts()))
    usable = numeric["price"].dropna()
    print(f"Coverage {len(usable)}/{len(raw)} ({len(usable)/len(raw):.1%}), including "
          f"{usable.eq(0).sum()} zero amounts. Upper price quantiles at 95% and 99% "
          f"are {usable.quantile(.95):.2f} and {usable.quantile(.99):.2f}.\n")
    out = Path("figures")
    out.mkdir(exist_ok=True)
    plot(numeric, absent, labels, out)


if __name__ == "__main__":
    main()
