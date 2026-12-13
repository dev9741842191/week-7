"""PulseCare Health Systems: Visual Health Report (Week 7 Individual Assignment)

Generates a box plot, an alert-encoded scatter plot, and a grouped bar plot
from patient vital sign records using Matplotlib and Seaborn.
"""
import os
import difflib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = "data/patient_data.csv"   # change to your CSV path
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")

# Expected column names (matched fuzzily against the real headers)
COLUMN_HINTS = {
    "disease": "Predicted Disease",
    "sbp": "Systolic Blood Pressure (mmHg)",
    "dbp": "Diastolic Blood Pressure (mmHg)",
    "bp_alert": "Blood Pressure Alert",
    "hr": "Heart Rate (bpm)",
    "hr_alert": "Heart Rate Alert",
}


# ---------------------------------------------------------------------------
# Data loading and cleaning
# ---------------------------------------------------------------------------
def find_column(df, hint):
    """Match an expected column name to the real header."""
    if hint in df.columns:
        return hint
    lowered = {c.lower().strip(): c for c in df.columns}
    match = difflib.get_close_matches(hint.lower(), lowered.keys(), n=1, cutoff=0.5)
    if not match:
        raise KeyError(f"No column like '{hint}'. Available: {list(df.columns)}")
    return lowered[match[0]]


def load_and_clean(path):
    """Load the CSV, resolve column names, drop duplicates/missing, tidy text."""
    df = pd.read_csv(path)
    print("Raw shape:", df.shape)
    cols = {k: find_column(df, v) for k, v in COLUMN_HINTS.items()}
    print("Column mapping:", cols)

    df = df.drop_duplicates()
    for k in ("sbp", "dbp", "hr"):
        df[cols[k]] = pd.to_numeric(df[cols[k]], errors="coerce")
    df = df.dropna(subset=list(cols.values()))
    for k in ("disease", "bp_alert", "hr_alert"):
        df[cols[k]] = df[cols[k]].astype(str).str.strip()
    df[cols["bp_alert"]] = df[cols["bp_alert"]].str.upper()
    print("Clean shape:", df.shape)
    return df, cols


# ---------------------------------------------------------------------------
# Task 3: Box plot with highlighted outliers
# ---------------------------------------------------------------------------
def iqr_outliers(data, group_col, value_col):
    """Return rows beyond the 1.5*IQR whiskers within each group."""
    q1 = data.groupby(group_col)[value_col].transform(lambda s: s.quantile(0.25))
    q3 = data.groupby(group_col)[value_col].transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    return data[(data[value_col] < q1 - 1.5 * iqr) | (data[value_col] > q3 + 1.5 * iqr)]


def plot_boxplot(df, cols):
    d, s = cols["disease"], cols["sbp"]
    outliers = iqr_outliers(df, d, s)
    order = sorted(df[d].unique())

    fig, ax = plt.subplots(figsize=(13, 7))
    # fliersize=0 hides default fliers so the highlighted ones are drawn instead
    sns.boxplot(data=df, x=d, y=s, order=order, hue=d, palette="Set2",
                legend=False, fliersize=0, ax=ax)
    sns.stripplot(data=outliers, x=d, y=s, order=order, color="red",
                  size=3.5, alpha=0.6, jitter=0.2, ax=ax)
    ax.set_title("Systolic Blood Pressure Across Predicted Diseases (outliers in red)",
                 fontsize=14, weight="bold")
    ax.set_xlabel("Predicted Disease")
    ax.set_ylabel("Systolic Blood Pressure (mmHg)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(f"{OUT_DIR}/task3_boxplot.png", dpi=300)
    plt.show()
    print(f"Outliers: {len(outliers)} of {len(df)}")
    print(outliers.groupby(d).size())


# ---------------------------------------------------------------------------
# Task 4a: Alert-encoded scatter plot
# ---------------------------------------------------------------------------
def plot_scatter(df, cols):
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(data=df, x=cols["sbp"], y=cols["dbp"], hue=cols["bp_alert"],
                    palette={"NORMAL": "#2a9d8f", "ABNORMAL": "#e63946"},
                    alpha=0.5, s=18, edgecolor=None, ax=ax)
    ax.set_title("Systolic vs Diastolic BP by Alert Status", fontsize=14, weight="bold")
    ax.set_xlabel("Systolic Blood Pressure (mmHg)")
    ax.set_ylabel("Diastolic Blood Pressure (mmHg)")
    plt.tight_layout()
    fig.savefig(f"{OUT_DIR}/task4a_scatter.png", dpi=300)
    plt.show()


# ---------------------------------------------------------------------------
# Task 4b: Grouped bar plot of average heart rate
# ---------------------------------------------------------------------------
def plot_grouped_bar(df, cols):
    d, hr, ha = cols["disease"], cols["hr"], cols["hr_alert"]
    order = sorted(df[d].unique())

    fig, ax = plt.subplots(figsize=(13, 7))
    sns.barplot(data=df, x=d, y=hr, hue=ha, order=order,
                estimator="mean", errorbar="sd", palette="viridis", ax=ax)
    ax.set_title("Average Heart Rate by Predicted Disease and Heart Rate Alert",
                 fontsize=14, weight="bold")
    ax.set_xlabel("Predicted Disease")
    ax.set_ylabel("Average Heart Rate (bpm)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(f"{OUT_DIR}/task4b_barplot.png", dpi=300)
    plt.show()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    df, cols = load_and_clean(DATA_PATH)
    print(df[[cols["sbp"], cols["dbp"], cols["hr"]]].describe().round(2))
    print(df[cols["disease"]].value_counts())
    print(df[cols["bp_alert"]].value_counts())
    print(df[cols["hr_alert"]].value_counts())

    plot_boxplot(df, cols)
    plot_scatter(df, cols)
    plot_grouped_bar(df, cols)


if __name__ == "__main__":
    main()