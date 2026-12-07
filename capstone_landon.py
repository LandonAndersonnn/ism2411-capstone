"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Landon
Date:   December 2026

Dataset: capstone_finance.csv — one row per small-business loan at a Florida
         community bank (about 5,000 loans, 11 columns).

Business Questions:
  1. Which industries default most often, and how much money do those
     defaults cost the bank?
  2. Does a borrower's credit score predict default? How much riskier is the
     lowest credit band than the highest?
  3. Are bigger loans riskier? Do the largest loans carry a bigger share of
     the bank's losses than their share of the loan count?

AI Disclosure: I used an AI assistant (Claude) to help write the cleaning,
analysis and chart code and to draft the report wording. I ran the script on
my own copy of the data and checked every number in the report against
the script's printed output.

How to run:  pip install pandas matplotlib seaborn
             python capstone_landon.py
The script reads data/capstone_finance.csv and writes charts/*.png,
data/clean_data.csv and Landon_Capstone_Report.pdf.
"""

import difflib
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

# Paths are relative to THIS file, so the script runs the same no matter
# which folder VS Code's terminal is sitting in (no hardcoded C:\ paths).
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "capstone_finance.csv"
CHART_DIR = BASE_DIR / "charts"
CLEAN_FILE = BASE_DIR / "data" / "clean_data.csv"
REPORT_FILE = BASE_DIR / "Landon_Capstone_Report.pdf"
CHART_DIR.mkdir(exist_ok=True)

# Set to False if you don't want chart windows popping up while it runs.
SHOW_CHARTS = True

sns.set_theme(style="whitegrid")
# Show "$" as a plain dollar sign (otherwise matplotlib treats $...$ as math).
plt.rcParams["text.parse_math"] = False
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"

# ── COLUMN SETTINGS ───────────────────────────────────────────
# The script finds each column automatically by name (after standardizing).
# If it ever picks the wrong one, type the exact column name here instead,
# e.g. COLUMNS["industry"] = "business_sector". Leave as None for auto.
COLUMNS = {
    "loan_id": None,       # unique loan number
    "date": None,          # origination / issue date
    "industry": None,      # business industry (the column with typos)
    "region": None,        # county / region / branch
    "amount": None,        # loan amount / principal
    "rate": None,          # interest rate
    "term": None,          # term in months
    "credit": None,        # credit score
    "status": None,        # loan status: Current / Paid Off / Default ...
    "employees": None,     # number of employees
}
KEYWORDS = {
    "loan_id": ["loan_id", "loan_number", "loan_no", "id"],
    "date": ["origination", "orig_date", "issue_date", "open_date",
             "start_date", "funded", "date"],
    "industry": ["industry", "sector", "business_type", "naics", "category"],
    "region": ["county", "region", "city", "branch", "territory", "market"],
    "amount": ["loan_amount", "principal", "amount_funded", "funded_amount",
               "original_amount", "amount"],
    "rate": ["interest_rate", "rate", "apr"],
    "term": ["term"],
    "credit": ["credit_score", "fico", "credit", "score"],
    "status": ["loan_status", "status", "outcome", "default"],
    "employees": ["employee", "headcount", "staff"],
}


def find_col(df, role, used):
    """Return the column that plays `role`, using COLUMNS first, then keywords."""
    if COLUMNS[role] and COLUMNS[role] in df.columns:
        return COLUMNS[role]
    for kw in KEYWORDS[role]:
        for col in df.columns:
            if col in used:
                continue
            if col == kw or kw in col.split("_") or (len(kw) > 4 and kw in col):
                return col
    return None


def money_to_float(series):
    """'$1,299.00' -> 1299.0 ; '-$45.00' or '($45.00)' -> -45.0 ; junk -> NaN."""
    s = series.astype("string").str.strip()
    negative = s.str.contains(r"^\(|^-|-\$", regex=True).fillna(False)
    number = pd.to_numeric(s.str.replace(r"[^0-9.]", "", regex=True), errors="coerce")
    return number.where(~negative, -number)


def parse_dates(series):
    """Try the common formats one by one; anything left (TBD, junk) -> NaT."""
    s = series.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in ["%Y-%m-%d", "%m/%d/%Y", "%m-%d-%Y", "%Y/%m/%d", "%m/%d/%y",
                "%d-%b-%Y", "%b %d, %Y", "%B %d, %Y", "%B %d %Y", "%b %d %Y",
                "%Y-%m-%d %H:%M:%S"]:
        todo = out.isna() & s.notna()
        if not todo.any():
            break
        out[todo] = pd.to_datetime(s[todo], format=fmt, errors="coerce")
    return out


def is_text(series):
    """True for text columns in both pandas 2 (object) and pandas 3 (str)."""
    return not (pd.api.types.is_numeric_dtype(series)
                or pd.api.types.is_datetime64_any_dtype(series)
                or pd.api.types.is_bool_dtype(series))


def dollars(x):
    """Format a number as $1.2M / $345K / $900 for readable findings."""
    if abs(x) >= 1e6:
        return f"${x / 1e6:,.1f}M"
    if abs(x) >= 1e3:
        return f"${x / 1e3:,.0f}K"
    return f"${x:,.0f}"


def finish_chart(filename):
    """Checklist: tight_layout, then savefig BEFORE show (avoids blank PNGs)."""
    plt.tight_layout()
    plt.savefig(CHART_DIR / filename, dpi=150, bbox_inches="tight")
    if SHOW_CHARTS:
        plt.show()
    plt.close()


# ── 1. LOAD ───────────────────────────────────────────────────
df = pd.read_csv(DATA_FILE)
RAW_ROWS = len(df)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Every step prints how many rows/cells it touched, so the console output
# doubles as the cleaning log for the report.
cleaning_log = []


def log(msg):
    print("  CLEAN:", msg)
    cleaning_log.append(msg)


print("\n=== CLEANING ===")

# Standardize column names: "Loan Amount" -> "loan_amount".
# Reason: spaces and capitals make columns easy to mistype in code.
df.columns = (df.columns.str.strip().str.lower()
              .str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_"))

# Work out which column is which and show the mapping, so a wrong guess is
# easy to spot (fix it in COLUMNS at the top if needed).
col, used = {}, set()
for role in ["loan_id", "status", "credit", "rate", "term", "employees",
             "amount", "date", "industry", "region"]:
    col[role] = find_col(df, role, used)
    if col[role]:
        used.add(col[role])
print("Column mapping:", col)
for needed in ["status", "industry", "amount", "credit"]:
    if col[needed] is None:
        raise SystemExit(f"Couldn't find the '{needed}' column. Columns are: "
                         f"{list(df.columns)}. Set COLUMNS['{needed}'] at the top.")

# Remove exact duplicate rows FIRST.
# Reason: an identical row is the same loan keyed in twice; keeping it would
# double-count that loan's dollars and its outcome.
before = len(df)
df = df.drop_duplicates()
log(f"Removed {before - len(df)} exact duplicate rows (same loan entered twice).")

# Money stored as text ("$1,299.00", "-$45.00") -> numbers.
# Reason: you can't sum or average text. Negatives are kept as negatives.
money_cols = []
for c in df.columns:
    if is_text(df[c]):
        vals = df[c].dropna().astype(str)
        if len(vals) and vals.str.contains(r"\$").mean() > 0.5:
            df[c] = money_to_float(df[c])
            money_cols.append(c)
log(f"Converted money-as-text columns to numbers: {money_cols}.")

# Percentages stored as text ("7.25%") -> numbers (7.25).
for c in df.columns:
    if is_text(df[c]):
        vals = df[c].dropna().astype(str)
        if len(vals) and vals.str.contains("%").mean() > 0.5:
            df[c] = pd.to_numeric(df[c].astype(str).str.replace("%", "").str.strip(),
                                  errors="coerce")
            log(f"Converted '{c}' from text percentages to numbers.")

# Numbers that came in as text because of a few junk entries (e.g. "N/A").
for role in ["credit", "rate", "term", "employees", "amount"]:
    c = col[role]
    if c and is_text(df[c]):
        df[c] = pd.to_numeric(df[c], errors="coerce")
        log(f"Converted '{c}' to numeric; junk text became blank.")

# Dates: parse every date column. Odd formats (03/14/2025) are read
# correctly; junk like "TBD" becomes NaT (missing) instead of crashing.
date_cols = [c for c in df.columns if "date" in c]
if col["date"] and col["date"] not in date_cols:
    date_cols.append(col["date"])
for c in date_cols:
    raw_filled = df[c].notna().sum()
    df[c] = parse_dates(df[c])
    log(f"Parsed '{c}' as dates; {raw_filled - df[c].notna().sum()} junk entries "
        f"(like 'TBD') became missing.")

# Drop loans with no usable origination date.
# Reason: without a date we can't place the loan in time or check that it is
# real; it's a small share of rows, so dropping them barely moves the totals.
if col["date"]:
    before = len(df)
    df = df[df[col["date"]].notna()]
    log(f"Dropped {before - len(df)} loans with a blank or unreadable "
        f"origination date ({(before - len(df)) / before:.1%} of rows).")

# Drop loans with no status.
# Reason: every business question depends on whether the loan defaulted;
# a loan with no recorded outcome can't answer any of them.
before = len(df)
df = df[df[col["status"]].notna() & (df[col["status"]].astype(str).str.strip() != "")]
log(f"Dropped {before - len(df)} loans with a blank loan status.")

# Category typos: fix case and extra spaces first, then map the leftover
# misspellings to the right name.
text_cols = [c for c in df.columns
             if is_text(df[c]) and c != col["loan_id"]
             and df[c].astype(str).str.strip().str.title().nunique() <= 40]
for c in text_cols:
    df[c] = df[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.title()
    counts = df[c].value_counts()
    print(f"\nValues in '{c}' after strip/title:\n{counts}")
    # A misspelling is a rare value that looks almost like a common one
    # (e.g. "Constrction" vs "Construction"). Map rare -> common only when the
    # spelling is at least 75% similar and the common one is 4x as frequent.
    fixes = {}
    for rare, n_rare in counts.items():
        for good, n_good in counts.items():
            if rare == good or n_good < 4 * n_rare:
                continue
            a = rare.lower().replace(" ", "")
            b = good.lower().replace(" ", "")
            if difflib.SequenceMatcher(None, a, b).ratio() >= 0.75:
                fixes[rare] = good
                break
    if fixes:
        df[c] = df[c].replace(fixes)
        log(f"Fixed misspellings in '{c}': {fixes}.")

# Blank text cells -> "Unknown".
# Reason: the loan itself is still valid, so we keep it and label the gap
# instead of throwing away its dollars and outcome.
for c in text_cols:
    n = df[c].isna().sum()
    if n:
        df[c] = df[c].fillna("Unknown")
        log(f"Filled {n} blank '{c}' values with 'Unknown'.")

# Impossible values that describe() reveals. Each rule is a business rule
# about what a real loan can look like.
before = len(df)
bad = pd.Series(False, index=df.index)
rules = []
if col["credit"]:
    rule = df[col["credit"]].notna() & ~df[col["credit"]].between(300, 850)
    rules.append((f"credit score outside 300-850 (the FICO range)", rule))
if col["rate"]:
    r = df[col["rate"]]
    top = 36 if r.median() > 1 else 0.36  # works if rates are 7.5 or 0.075
    rules.append((f"interest rate <= 0 or above {top}", r.notna() & ((r <= 0) | (r > top))))
if col["term"]:
    rules.append(("term outside 1-360 months",
                  df[col["term"]].notna() & ~df[col["term"]].between(1, 360)))
if col["amount"]:
    rules.append(("loan amount zero or negative (a loan can't be <= $0)",
                  df[col["amount"]].notna() & (df[col["amount"]] <= 0)))
if col["employees"]:
    rules.append(("negative employee count",
                  df[col["employees"]].notna() & (df[col["employees"]] < 0)))
if col["date"]:
    d = df[col["date"]]
    rules.append(("origination date in the future or before 1990",
                  (d > pd.Timestamp.today()) | (d < pd.Timestamp("1990-01-01"))))
# Placeholder numbers people type when they don't know a value
# (columns that already have their own rule above are skipped).
for c in df.select_dtypes("number").columns:
    if c in (col["credit"], col["rate"], col["term"]):
        continue
    rules.append((f"placeholder value (9999 / 99999 / 999999) in '{c}'",
                  df[c].isin([9999, 99999, 999999])))
for label, mask in rules:
    if mask.sum():
        log(f"Removed {mask.sum()} rows with {label}.")
    bad |= mask
df = df[~bad]
print(f"  Impossible-value rows removed: {before - len(df)}")

# Blank numbers -> median, when only a few are blank.
# Reason: the median isn't pulled around by a few huge loans, and with a low
# share missing the effect on group totals is tiny. If a lot is missing
# (over 10%), the blanks probably MEAN something (e.g. no recovery yet on a
# current loan), so we leave them alone.
for c in df.select_dtypes("number").columns:
    n = df[c].isna().sum()
    if 0 < n <= 0.10 * len(df):
        med = df[c].median()
        df[c] = df[c].fillna(med)
        log(f"Filled {n} blank '{c}' values with the median ({med:,.2f}).")
    elif n:
        log(f"Left {n} blank '{c}' values as-is ({n / len(df):.0%} blank; "
            f"blanks likely mean 'not applicable').")

df = df.reset_index(drop=True)
CLEAN_ROWS = len(df)
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
STATUS, INDUSTRY, AMOUNT, CREDIT = col["status"], col["industry"], col["amount"], col["credit"]

# Defaulted = status says default / charged off / written off.
status_l = df[STATUS].astype(str).str.strip().str.lower()
if set(status_l.unique()) <= {"yes", "no", "true", "false", "1", "0", "y", "n", "1.0", "0.0"}:
    df["is_default"] = status_l.isin(["yes", "true", "1", "y", "1.0"])
else:
    df["is_default"] = status_l.str.contains("default|charg|written|write")
if df["is_default"].sum() == 0:
    raise SystemExit(f"No defaulted loans found. Status values are: "
                     f"{df[STATUS].unique()}. Edit the 'defaulted' rule in section 3.")

# Negative amounts that mean something: in a loan file a negative dollar
# figure (net gain/loss, recovery, balance...) is money the bank lost. We
# KEEP the negatives — they are the losses — and turn them into a positive
# "loss" column. If no column has negatives, the loss is the amount lent on
# defaulted loans (money at risk).
neg_cols = [c for c in money_cols if c != AMOUNT and (df[c] < 0).sum() > 0]
if neg_cols:
    LOSS_SOURCE = max(neg_cols, key=lambda c: (df[c] < 0).sum())
    df["loss"] = (-df[LOSS_SOURCE]).clip(lower=0).fillna(0)
    LOSS_LABEL = "losses"
    LOSS_NOTE = f"Losses = the negative amounts in '{LOSS_SOURCE}'."
else:
    LOSS_SOURCE = None
    df["loss"] = np.where(df["is_default"], df[AMOUNT], 0.0)
    LOSS_LABEL = "dollars lent on defaulted loans"
    LOSS_NOTE = "Losses = full amount lent on each defaulted loan (money at risk)."
print(f"\nLoss measure: {LOSS_NOTE}")

# Credit-score bands (standard FICO ranges).
df["credit_band"] = pd.cut(df[CREDIT], bins=[299, 579, 669, 739, 799, 850],
                           labels=["Poor (300-579)", "Fair (580-669)", "Good (670-739)",
                                   "Very Good (740-799)", "Exceptional (800-850)"])

# Loan-size tiers: four equal-count groups (quartiles) by amount lent.
df["size_tier"] = pd.qcut(df[AMOUNT], 4, labels=["Smallest 25%", "Second 25%",
                                                 "Third 25%", "Largest 25%"])
if col["date"]:
    df["orig_year"] = df[col["date"]].dt.year
    df["orig_quarter"] = df[col["date"]].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
PORT_RATE = df["is_default"].mean()
TOTAL_LENT = df[AMOUNT].sum()
TOTAL_LOSS = df["loss"].sum()
print(f"\nLoans: {CLEAN_ROWS:,}   Total lent: {dollars(TOTAL_LENT)}   "
      f"Portfolio default rate: {PORT_RATE:.1%}   Total {LOSS_LABEL}: {dollars(TOTAL_LOSS)}")
print("\nLoans by status:")
print(df[STATUS].value_counts())
if col["region"]:
    print("\nDollars lent by region:")
    print(df.groupby(col["region"])[AMOUNT].sum().sort_values(ascending=False))

findings = []  # each finding sentence is reused in the PDF report

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Q1: Which industries default most often, and how much money do those
#     defaults cost the bank?
q1 = (df.groupby(INDUSTRY)
        .agg(loans=("is_default", "size"), defaults=("is_default", "sum"),
             default_rate=("is_default", "mean"), loss=("loss", "sum"))
        .query("loans >= 30")          # ignore tiny groups like "Unknown"
        .sort_values("default_rate", ascending=False))
print("\nQ1 — default rate and losses by industry:")
print(q1)
worst, best = q1.index[0], q1.index[-1]
w = q1.loc[worst]
loss_share = w["loss"] / TOTAL_LOSS if TOTAL_LOSS else 0
q1_finding = (f"{worst} loans default at {w['default_rate']:.1%}, "
              f"{w['default_rate'] / PORT_RATE:.1f}x the portfolio rate of {PORT_RATE:.1%} "
              f"and well above {best} ({q1.loc[best, 'default_rate']:.1%}). "
              f"{worst} accounts for {dollars(w['loss'])} of {LOSS_LABEL}, "
              f"{loss_share:.0%} of the bank's total {dollars(TOTAL_LOSS)}.")
if col["region"]:
    known = df[df[col["region"]] != "Unknown"]
    by_region = (known.groupby([col["region"], INDUSTRY])["is_default"].mean()
                   .reset_index().sort_values("is_default", ascending=False)
                   .groupby(col["region"]).head(1))
    n_same = (by_region[INDUSTRY] == worst).sum()
    q1_finding += (f" It is the riskiest industry in {n_same} of "
                   f"{len(by_region)} {col['region'].replace('_', ' ')} groups.")
findings.append(q1_finding)

plt.figure(figsize=(10, 5.5))
order = q1.index.tolist()
colors = [ORANGE if i == worst else BLUE for i in order]
ax = sns.barplot(x=q1["default_rate"] * 100, y=order, hue=order, palette=colors,
                 legend=False, orient="h")
ax.axvline(PORT_RATE * 100, color=GRAY, linestyle="--", linewidth=1.5,
           label=f"Portfolio average ({PORT_RATE:.1%})")
ax.legend(loc="lower right")
for i, ind in enumerate(order):
    ax.text(q1.loc[ind, "default_rate"] * 100 + 0.3, i,
            f"{q1.loc[ind, 'default_rate']:.1%}  ·  {dollars(q1.loc[ind, 'loss'])} lost",
            va="center", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
ax.set_xlim(0, q1["default_rate"].max() * 100 * 1.35)
plt.title("Default Rate by Industry (label: default rate · dollars lost)")
plt.xlabel("Default rate (% of loans that defaulted)")
plt.ylabel("Industry")
finish_chart("q1_default_rate_by_industry.png")
# Finding: the riskiest industry defaults well above the portfolio average
# and carries an outsized share of losses (exact numbers print above).
print("FINDING 1:", q1_finding)

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Q2: Does a borrower's credit score predict default? How much riskier is
#     the lowest credit band than the highest?
q2 = (df.groupby("credit_band", observed=True)
        .agg(loans=("is_default", "size"), default_rate=("is_default", "mean"),
             avg_amount=(AMOUNT, "mean"))
        .query("loans >= 20"))
print("\nQ2 — default rate by credit-score band:")
print(q2)
low, high = q2.index[0], q2.index[-1]
corr = df[CREDIT].corr(df["is_default"].astype(float))
ratio = q2.loc[low, "default_rate"] / max(q2.loc[high, "default_rate"], 1e-9)
q2_finding = (f"Borrowers scored {low} default at {q2.loc[low, 'default_rate']:.1%}, "
              f"versus {q2.loc[high, 'default_rate']:.1%} for {high} borrowers "
              f"({ratio:.1f}x as often). Every step down in credit band "
              + ("raises" if q2["default_rate"].is_monotonic_decreasing else "mostly raises")
              + f" the default rate (correlation between score and default: {corr:.2f}).")
findings.append(q2_finding)

plt.figure(figsize=(10, 5.5))
ax = sns.barplot(x=[str(b) for b in q2.index], y=q2["default_rate"] * 100, color=BLUE)
for i, (rate, n) in enumerate(zip(q2["default_rate"], q2["loans"])):
    ax.text(i, rate * 100 + 0.3, f"{rate:.1%}\n({n:,} loans)", ha="center",
            va="bottom", fontsize=9)
ax.set_ylim(0, q2["default_rate"].max() * 100 * 1.25)
plt.title("Default Rate by Borrower Credit-Score Band")
plt.xlabel("Credit-score band (FICO)")
plt.ylabel("Default rate (% of loans)")
finish_chart("q2_default_rate_by_credit_band.png")
# Finding: default risk falls as credit score rises (exact numbers above).
print("FINDING 2:", q2_finding)

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Q3: Are bigger loans riskier? Do the largest loans carry a bigger share of
#     the bank's losses than their share of the loan count?
q3 = (df.groupby("size_tier", observed=True)
        .agg(loans=("is_default", "size"), default_rate=("is_default", "mean"),
             min_amt=(AMOUNT, "min"), max_amt=(AMOUNT, "max"),
             lent=(AMOUNT, "sum"), loss=("loss", "sum")))
q3["share_of_loans"] = q3["loans"] / q3["loans"].sum()
q3["share_of_lent"] = q3["lent"] / q3["lent"].sum()
q3["share_of_loss"] = q3["loss"] / q3["loss"].sum() if TOTAL_LOSS else 0
print("\nQ3 — loan-size tiers:")
print(q3)
big = q3.loc["Largest 25%"]
small = q3.loc["Smallest 25%"]
q3_finding = (f"The largest quarter of loans ({dollars(big['min_amt'])}-"
              f"{dollars(big['max_amt'])}) is 25% of loans but {big['share_of_lent']:.0%} "
              f"of dollars lent and {big['share_of_loss']:.0%} of {LOSS_LABEL}. "
              f"Their default rate is {big['default_rate']:.1%} vs "
              f"{small['default_rate']:.1%} for the smallest quarter, so "
              + ("size and risk compound: big loans default more AND lose more per default."
                 if big["default_rate"] > small["default_rate"] * 1.1 else
                 "big loans don't default more often, but each default costs far more.")
              )
findings.append(q3_finding)

tier_labels = [f"{t}\n{dollars(r['min_amt'])}-{dollars(r['max_amt'])}"
               for t, r in q3.iterrows()]
x = np.arange(len(q3))
plt.figure(figsize=(10, 5.5))
plt.bar(x - 0.2, q3["share_of_loans"] * 100, width=0.38, color=BLUE, label="Share of loans")
plt.bar(x + 0.2, q3["share_of_loss"] * 100, width=0.38, color=ORANGE,
        label=f"Share of {LOSS_LABEL}")
for i, (a, b) in enumerate(zip(q3["share_of_loans"], q3["share_of_loss"])):
    plt.text(i - 0.2, a * 100 + 0.8, f"{a:.0%}", ha="center", fontsize=9)
    plt.text(i + 0.2, b * 100 + 0.8, f"{b:.0%}", ha="center", fontsize=9)
plt.xticks(x, tier_labels)
plt.ylim(0, max(q3["share_of_loss"].max(), 0.25) * 100 * 1.2)
plt.legend(loc="upper left")
plt.title("Share of Loans vs. Share of Losses, by Loan Size")
plt.xlabel("Loan-size tier (quartiles of amount lent)")
plt.ylabel("Percent of portfolio total (%)")
finish_chart("q3_losses_by_loan_size.png")
# Finding: losses are concentrated in the largest loans (numbers above).
print("FINDING 3:", q3_finding)

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv(CLEAN_FILE, index=False)
print(f"\nClean data saved to {CLEAN_FILE.relative_to(BASE_DIR)}")

# ── 9. BUILD PDF REPORT ───────────────────────────────────────
# Writes the 2-page report with the real numbers from this run, so the
# report always matches the code. Edit the wording below if you like.
recommendation = (
    f"Recommendation: tighten underwriting where risk and dollars overlap. "
    f"(1) Require a higher minimum credit score, or price the risk with a higher "
    f"rate, for {low} borrowers, who default {ratio:.1f}x as often as {high} borrowers. "
    f"(2) Put {worst} loans through extra review (collateral, cash-flow coverage, a "
    f"lower maximum loan size), since that industry defaults at "
    f"{w['default_rate']:.1%} against a {PORT_RATE:.1%} average. "
    f"(3) Add a second-approver rule for loans above {dollars(big['min_amt'])}: the "
    f"largest quarter of loans holds {big['share_of_loss']:.0%} of {LOSS_LABEL}, so "
    f"preventing a few big defaults saves more than preventing many small ones.")
questions = [
    "Which industries default most often, and how much money do those defaults cost the bank?",
    "Does a borrower's credit score predict default? How much riskier is the lowest "
    "credit band than the highest?",
    "Are bigger loans riskier? Do the largest loans carry a bigger share of losses "
    "than their share of the loan count?",
]
data_note = (f"Data: {RAW_ROWS:,} rows of small-business loans from a Florida community "
             f"bank (capstone_finance.csv). After removing duplicates, unreadable dates, "
             f"blank outcomes and impossible values, and fixing typos and money stored as "
             f"text, {CLEAN_ROWS:,} loans remain, totaling {dollars(TOTAL_LENT)} lent. "
             f"{PORT_RATE:.1%} of them defaulted, for {dollars(TOTAL_LOSS)} in {LOSS_LABEL}. "
             f"{LOSS_NOTE}")


def wrap(fig, x, y, text, width=100, size=10, weight="normal", gap=0.0185):
    """Write wrapped text on a PDF page starting at (x, y); return the next y."""
    for line in textwrap.wrap(text, width):
        fig.text(x, y, line, fontsize=size, weight=weight, va="top")
        y -= gap * size / 10
    return y - 0.006


def image(fig, y_top, path, height=0.33):
    """Place a saved chart PNG on the page under y_top; return the next y."""
    img = plt.imread(path)
    ax = fig.add_axes([0.08, y_top - height, 0.84, height])
    ax.imshow(img)
    ax.axis("off")
    return y_top - height - 0.012


with PdfPages(REPORT_FILE) as pdf:
    # Page 1: title, data, questions, finding 1 + chart
    fig = plt.figure(figsize=(8.5, 11))
    y = 0.955
    fig.text(0.08, y, "Small-Business Loan Portfolio: Where the Risk Is", fontsize=17,
             weight="bold", va="top")
    y -= 0.032
    fig.text(0.08, y, f"Landon  ·  ISM2411 Capstone  ·  {pd.Timestamp.today():%B %Y}",
             fontsize=10, color=GRAY, va="top")
    y -= 0.03
    y = wrap(fig, 0.08, y, data_note)
    y -= 0.004
    fig.text(0.08, y, "Business questions", fontsize=12, weight="bold", va="top")
    y -= 0.024
    for i, q in enumerate(questions, 1):
        y = wrap(fig, 0.10, y, f"{i}. {q}", width=96)
    y -= 0.006
    fig.text(0.08, y, "1. Industry risk", fontsize=12, weight="bold", va="top")
    y -= 0.024
    y = wrap(fig, 0.08, y, findings[0])
    image(fig, y, CHART_DIR / "q1_default_rate_by_industry.png", height=0.40)
    pdf.savefig(fig)
    plt.close(fig)

    # Page 2: findings 2-3 + charts, conclusion
    fig = plt.figure(figsize=(8.5, 11))
    y = 0.955
    fig.text(0.08, y, "2. Credit score and default", fontsize=12, weight="bold", va="top")
    y -= 0.024
    y = wrap(fig, 0.08, y, findings[1])
    y = image(fig, y, CHART_DIR / "q2_default_rate_by_credit_band.png", height=0.27)
    fig.text(0.08, y, "3. Loan size and losses", fontsize=12, weight="bold", va="top")
    y -= 0.024
    y = wrap(fig, 0.08, y, findings[2])
    y = image(fig, y, CHART_DIR / "q3_losses_by_loan_size.png", height=0.27)
    fig.text(0.08, y, "Conclusion", fontsize=12, weight="bold", va="top")
    y -= 0.024
    y = wrap(fig, 0.08, y, "The bank's losses are not spread evenly: they cluster in one "
             "industry, in the weakest credit bands and in the largest loans. "
             + recommendation)
    pdf.savefig(fig)
    plt.close(fig)

print(f"Report saved to {REPORT_FILE.name}")
print("\nCapstone complete.")
