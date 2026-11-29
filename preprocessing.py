"""Fold-fitted survey features. Inference requires only NumPy and pandas."""
from collections import Counter
from dataclasses import asdict, dataclass
import json
import re
import unicodedata

import numpy as np
import pandas as pd

FEATURE_COLUMNS = {
    "ease": "How easy do you think it would be for someone with no prior experience to start playing this sport recreationally? Rate it on a scale from 0 to 10, where 0 means extremely difficult and 10 means extremely easy.",
    "strategy": "Success in this sport depends heavily on strategy and planning.",
    "injury": "Players must be comfortable with a high risk of injury.",
    "individual": "Individual brilliance can outweigh teamwork in this sport.",
    "venue": "Where might you play this sport?",
    "season": "During which seasons would you be most likely to play this sport recreationally in Toronto?",
    "music": "What types of music do you most associate with this sport?",
    "food": "What foods and drinks do you associate with watching this sport in the place or culture you know best?",
    "colour": "What colour do you associate with this sport?",
    "song": "Which song do you associate with this sport?",
    "feeling": "How do you feel when you watch this sport?",
    "price": "How much would you be willing to pay for a decent seat at a professional competition of this sport?",
}
LIKERT = dict(zip(("strongly disagree", "disagree", "neutral", "agree", "strongly agree"), range(1, 6)))
LIKERT_FIELDS = ("strategy", "injury", "individual")
NUMERIC = ("ease", *LIKERT_FIELDS, "price")
MULTI = ("venue", "season", "music")
TEXT = ("food", "colour", "song", "feeling")
MISSING = {"", "na", "n/a", "nan", "null", "not applicable", "-", "—", "?"}
FIELD_MISSING = {
    "colour": {"none", "no colour", "no color"},
    "song": {"none", "nothing", "no idea", "no song", "no particular song", "don't know",
             "i don't know", "unknown", "idk"},
}
COLOURS = set("black white gray red orange yellow green blue purple pink brown beige gold silver maroon violet turquoise teal navy cyan lavender cream tan indigo magenta".split())


def normalize(value):
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKC", str(value)).casefold().replace("’", "'")
    return " ".join(value.split())


def is_missing(field, value):
    value = normalize(value)
    return value in MISSING or value.rstrip(".!?") in FIELD_MISSING.get(field, ())


def multi_select(value):
    return sorted({part.strip() for part in re.split("[,;]", normalize(value)) if part.strip()})


ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
WORD_AMOUNTS = {word: n for n, word in enumerate(ONES)}
for tens, word in enumerate(TENS, 2):
    WORD_AMOUNTS[word] = tens * 10
    WORD_AMOUNTS.update({f"{word} {unit}": tens * 10 + n for n, unit in enumerate(ONES[1:10], 1)})

_AMOUNT = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,3}(?: [0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+"
_CASH = rf"(?<![\w.,])(?P<prefix>(?:cad|usd)\s*)?(?P<symbol>[$€£]\s*)?(?P<sign>[+-]?)\s*(?P<n>{_AMOUNT})(?P<k>k\b)?(?P<suffix>\s*(?:[$€£]|(?:cad|usd|canadian dollars?|dollars?|bucks)\b))?(?![\w]|[.,][0-9])"
_CASH = re.compile(_CASH)
_ZERO = re.compile(r"^(?:(?:zero|none|nothing)(?:$|[,.!]| i do)|(?:not (?:really )?willing|no willing|unwilling)(?:$|[ .!])|i (?:would not|wouldn't|wouldnt) pay\b)")


def parse_price(value):
    """Return (nominal nonnegative amount or NaN, parsing category)."""
    if is_missing("price", value):
        return np.nan, "missing"
    raw = normalize(value)
    if re.search(r"\b(?:scale|out of)\b|\d\s*%|\d(?:\.\d+)?e[+-]?\d", raw):
        return np.nan, "non_price_number"
    if re.search(r"\d\s*,\s*\d", re.sub(r"\b\d{1,3}(?:,\d{3})+(?!\d)", "", raw)):
        return np.nan, "ambiguous_separator"
    words = re.sub(r" (?:canadian )?(?:dollars?|bucks)$", "", raw.rstrip(".")).replace("-", " ")
    if words in WORD_AMOUNTS:
        return float(WORD_AMOUNTS[words]), "number_words"
    # Normalize range separators without losing the sign of a standalone negative.
    raw = re.sub(r"(?:(?<=\d)|(?<=\d[$€£]))\s*[-–—]\s*(?=[$€£\d])", " to ", raw)
    matches = list(_CASH.finditer(raw))
    if not matches:
        if raw == "none" or raw == "nothing" or _ZERO.match(raw):
            return 0.0, "explicit_zero"
        return np.nan, "ambiguous_text"
    amounts = []
    for match in matches:
        number = float(match["n"].replace(",", "").replace(" ", ""))
        if not np.isfinite(number) or match["sign"] == "-":
            return np.nan, "invalid_amount"
        number *= 1000 if match["k"] else 1
        if not np.isfinite(number):
            return np.nan, "invalid_amount"
        amounts.append(number)
    if _ZERO.match(raw):
        return np.nan, "conditional_amounts"
    if len(matches) == 2 and raw[matches[0].end():matches[1].start()].strip() == "to":
        if amounts[0] > amounts[1]:
            return np.nan, "reversed_range"
        currencies = [currency for currency, pattern in
                      (("cad", r"\bcad\b|canadian dollars?"), ("usd", r"\busd\b"),
                       ("eur", "€"), ("gbp", "£")) if re.search(pattern, raw)]
        if len(currencies) > 1:
            return np.nan, "conditional_amounts"
        return amounts[0] / 2 + amounts[1] / 2, "range"
    if len(matches) != 1:
        return np.nan, "conditional_amounts"
    match = matches[0]
    if match["prefix"] or match["symbol"] or match["suffix"]:
        return amounts[0], "currency"
    if match["k"]:
        return amounts[0], "thousands_suffix"
    if re.fullmatch(r"(?:(?:around|about|under|up to|at most|maybe) )?" + rf"(?:{_AMOUNT})[.!]?", raw):
        return amounts[0], "number"
    return np.nan, "unqualified_number"


def numeric_value(field, value):
    if field == "price":
        return parse_price(value)[0]
    if field != "ease":
        return float(LIKERT.get(normalize(value), np.nan))
    try:
        rating = float(normalize(value))
    except ValueError:
        return np.nan
    return rating if 0 <= rating <= 10 else np.nan


def words(field, value):
    value = re.sub(r"\[(?:this sport|a competition|a team in this sport)\]", " ", normalize(value))
    if field == "food":
        value = re.sub(r"\bhot[ -]?dogs?\b", "hotdog", value)
    if field == "colour":
        value = re.sub(r"\bgrey\b", "gray", value)
    return re.findall(r"[^\W_]+(?:'[^\W_]+)?", value)


@dataclass(frozen=True)
class PreprocessingConfig:
    likert: str = "ordinal"
    text_weight: str = "binary"
    word_ngrams: int = 1
    song_chars: bool = False
    min_df: int = 3
    max_terms: int = 150
    colour: str = "palette"
    price: str = "log"
    missing_indicators: bool = True
    scale_numeric: bool = True
    min_option_fraction: float = 0.0

    def __post_init__(self):
        for name, options in {
            "likert": {"ordinal", "onehot"}, "text_weight": {"binary", "count", "tfidf"},
            "word_ngrams": {1, 2}, "colour": {"palette", "text"}, "price": {"raw", "log", "clip"},
        }.items():
            if getattr(self, name) not in options:
                raise ValueError(f"Invalid {name}")
        if self.min_df < 1 or self.max_terms < 1 or not 0 <= self.min_option_fraction < .5:
            raise ValueError("Invalid vocabulary thresholds")


class SurveyPreprocessor:
    """Encode raw survey questions as a dense float64 matrix."""

    def __init__(self, config=None):
        self._config = config if config is not None else PreprocessingConfig()
        self._state = None

    @property
    def config(self):
        return self._config

    def _terms(self, field, value):
        tokens = words(field, value)
        if field == "colour" and self.config.colour == "palette":
            colours = set(tokens) & COLOURS
            return Counter(colours or ({"<other>"} if tokens else set()))
        if field == "song" and self.config.song_chars:
            text = " ".join(tokens)
            return Counter(text[i:i + n] for n in (3, 4) for i in range(len(text) - n + 1))
        terms = Counter(tokens)
        if self.config.word_ngrams == 2:
            terms.update(f"{first} {second}" for first, second in zip(tokens, tokens[1:]))
        return terms

    def _prepare(self, X):
        missing = set(FEATURE_COLUMNS.values()) - set(X.columns)
        if missing:
            raise ValueError(f"Missing survey columns: {sorted(missing)}")
        if X.columns[X.columns.isin(FEATURE_COLUMNS.values())].has_duplicates:
            raise ValueError("Duplicate survey columns")
        values, absent = {}, {}
        for field, column in FEATURE_COLUMNS.items():
            responses = X[column].tolist()
            if field in NUMERIC:
                values[field] = np.array([numeric_value(field, value) for value in responses])
                absent[field] = ~np.isfinite(values[field])
            else:
                absent[field] = np.array([is_missing(field, value) for value in responses], dtype=bool)
                parser = multi_select if field in MULTI else lambda value: self._terms(field, value)
                values[field] = [parser(value) if not skip else () for value, skip in zip(responses, absent[field])]
        return values, absent

    def _price_values(self, values, cap):
        if self.config.price == "log":
            return np.log1p(values)
        if self.config.price == "clip" and cap is not None:
            return np.minimum(values, cap)
        return values

    def fit(self, X):
        if not len(X):
            raise ValueError("Cannot fit on zero rows")
        values, absent = self._prepare(X)
        state = {"numeric": {}, "terms": {}}
        for field in NUMERIC:
            observed = values[field][~absent[field]]
            cap = None
            if field == "price":
                if len(observed) and self.config.price == "clip":
                    cap = float(np.quantile(observed, .95))
                observed = self._price_values(observed, cap)
            # Work in bounded units to keep scaling finite even for extreme finite prices.
            unit = float(max(1.0, observed.max(initial=0))) if self.config.scale_numeric else 1.0
            observed = observed / unit
            ordered = np.sort(observed)
            n = len(ordered)
            median = float(ordered[(n - 1) // 2] / 2 + ordered[n // 2] / 2) if n else 0.0
            filled = np.full(len(X), median)
            filled[~absent[field]] = observed
            center = float(filled.mean()) if self.config.scale_numeric else 0.0
            scale = float(filled.std()) if self.config.scale_numeric else 1.0
            state["numeric"][field] = [median, center, scale or 1.0, cap, unit]
        for field in (*MULTI, *TEXT):
            df = Counter(term for row in values[field] for term in row)
            if field in MULTI:
                fraction = self.config.min_option_fraction
                terms = sorted(term for term, count in df.items() if fraction <= count / len(X) <= 1 - fraction)
            elif field == "colour" and self.config.colour == "palette":
                terms = sorted(COLOURS | {"<other>"})
            else:
                ranked = sorted(df, key=lambda term: (-df[term], term))
                terms = sorted([term for term in ranked if df[term] >= self.config.min_df][:self.config.max_terms])
            state["terms"][field] = {term: float(np.log((1 + len(X)) / (1 + df[term])) + 1)
                                     if self._uses_tfidf(field) else 1.0 for term in terms}
        self._state = state
        return self

    def _uses_tfidf(self, field):
        return (self.config.text_weight == "tfidf" and field in TEXT
                and (field != "colour" or self.config.colour == "text"))

    def _require_fitted(self):
        if self._state is None:
            raise ValueError("Fit the preprocessor before use")

    def transform(self, X):
        self._require_fitted()
        values, absent = self._prepare(X)
        blocks = []
        for field in FEATURE_COLUMNS:
            if field in LIKERT_FIELDS and self.config.likert == "onehot":
                block = values[field][:, None] == np.arange(1, 6)
            elif field in NUMERIC:
                median, center, scale, cap, unit = self._state["numeric"][field]
                numbers = self._price_values(values[field], cap) if field == "price" else values[field]
                with np.errstate(over="ignore"):
                    column = (np.where(absent[field], median, numbers / unit) - center) / scale
                block = np.nan_to_num(column)[:, None]
            else:
                vocab = self._state["terms"][field]
                columns = {term: i for i, term in enumerate(vocab)}
                block = np.zeros((len(X), len(vocab)))
                weighted = field in TEXT and (field != "colour" or self.config.colour == "text")
                for i, row in enumerate(values[field]):
                    for term in row:
                        if term in columns:
                            count = row[term] if weighted and self.config.text_weight != "binary" else 1
                            block[i, columns[term]] = count * vocab[term]
                if self._uses_tfidf(field):
                    norms = np.linalg.norm(block, axis=1, keepdims=True)
                    np.divide(block, norms, out=block, where=norms > 0)
            blocks.append(block)
            if self.config.missing_indicators:
                blocks.append(absent[field][:, None])
        return np.concatenate(blocks, axis=1).astype(np.float64, copy=False)

    def get_feature_names_out(self):
        self._require_fitted()
        names = []
        for field in FEATURE_COLUMNS:
            if field in LIKERT_FIELDS and self.config.likert == "onehot":
                names.extend(f"{field}:{level}" for level in LIKERT)
            elif field in NUMERIC:
                names.append(field)
            else:
                names.extend(f"{field}:{term}" for term in self._state["terms"][field])
            if self.config.missing_indicators:
                names.append(f"{field}:<missing>")
        return np.array(names, dtype=str)

    @property
    def n_features_out_(self):
        return len(self.get_feature_names_out())

    def save(self, path):
        self._require_fitted()
        payload = json.dumps({"version": 1, "config": asdict(self.config), "state": self._state},
                             allow_nan=False, ensure_ascii=False)
        with open(path, "wb") as file:
            np.savez_compressed(file, metadata=np.frombuffer(payload.encode("utf-8"), dtype=np.uint8))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            payload = json.loads(archive["metadata"].tobytes())
        if payload["version"] != 1:
            raise ValueError("Unsupported preprocessing artifact version")
        fitted = cls(PreprocessingConfig(**payload["config"]))
        fitted._state = payload["state"]
        return fitted
