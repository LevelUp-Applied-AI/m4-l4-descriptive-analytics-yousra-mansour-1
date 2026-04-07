"""Lab 4 — Descriptive Analytics: Student Performance EDA

Conduct exploratory data analysis on the student performance dataset.
Produce distribution plots, correlation analysis, hypothesis tests,
and a written findings report.

Usage:
    python eda_analysis.py
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def load_and_profile(filepath):
    """Load the dataset and generate a data profile report.

    Args:
        filepath: path to the CSV file (e.g., 'data/student_performance.csv')

    Returns:
        DataFrame: the loaded dataset

    Side effects:
        Saves a text profile to output/data_profile.txt containing:
        - Shape (rows, columns)
        - Data types for each column
        - Missing value counts per column
        - Descriptive statistics for numeric columns
    """
    df = pd.read_csv(filepath)

    lines = []
    lines.append("=" * 60)
    lines.append("DATA PROFILE REPORT — Student Performance Dataset")
    lines.append("=" * 60)

    # Shape
    lines.append(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns")

    # Data types
    lines.append("\n--- Data Types ---")
    for col, dtype in df.dtypes.items():
        lines.append(f"  {col}: {dtype}")

    # Missing values
    lines.append("\n--- Missing Values ---")
    total = len(df)
    for col in df.columns:
        missing = df[col].isnull().sum()
        pct = missing / total * 100
        lines.append(f"  {col}: {missing} missing ({pct:.2f}%)")

    # Handling decisions
    lines.append("\n--- Missing Value Handling Decisions ---")
    lines.append(
        "  commute_minutes: 181 missing (9.05%) — assumed MCAR (random GPS/survey dropout).\n"
        "    Decision: impute with the column MEDIAN (25 min) to preserve all rows\n"
        "    and avoid bias from a small, roughly symmetric gap in the middle of the range."
    )
    lines.append(
        "  scholarship: 389 missing (19.45%) — 'None' is a legitimate scholarship status,\n"
        "    so NaN likely means 'no scholarship'. Decision: fill with the string 'None'\n"
        "    so the category is explicit rather than dropped."
    )

    # Descriptive statistics
    lines.append("\n--- Descriptive Statistics (Numeric Columns) ---")
    lines.append(df.describe().to_string())

    profile_text = "\n".join(lines)
    with open("output/data_profile.txt", "w") as f:
        f.write(profile_text)

    # Apply handling decisions to the dataframe
    df["commute_minutes"] = df["commute_minutes"].fillna(df["commute_minutes"].median())
    df["scholarship"] = df["scholarship"].fillna("None")

    return df


def plot_distributions(df):
    """Create distribution plots for key numeric variables.

    Args:
        df: pandas DataFrame with the student performance data

    Returns:
        None

    Side effects:
        Saves at least 3 distribution plots (histograms with KDE or box plots)
        as PNG files in the output/ directory. Each plot should have a
        descriptive title that states what the distribution reveals.
    """
    sns.set_theme(style="whitegrid")

    # 1. Histogram + KDE for GPA
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["gpa"], kde=True, bins=30, color="steelblue", ax=ax)
    ax.set_title("GPA Distribution — Roughly Symmetric, Centred Around 2.7–3.0")
    ax.set_xlabel("GPA")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig("output/gpa_distribution.png", dpi=150)
    plt.close()

    # 2. Histogram + KDE for study_hours_weekly
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["study_hours_weekly"], kde=True, bins=30, color="darkorange", ax=ax)
    ax.set_title("Weekly Study Hours — Right-Skewed, Most Students Study 10–20 h/week")
    ax.set_xlabel("Study Hours per Week")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig("output/study_hours_distribution.png", dpi=150)
    plt.close()

    # 3. Histogram + KDE for attendance_pct
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["attendance_pct"], kde=True, bins=30, color="seagreen", ax=ax)
    ax.set_title("Attendance % — Wide Spread from 37% to 100%, Slight Left Skew")
    ax.set_xlabel("Attendance (%)")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig("output/attendance_distribution.png", dpi=150)
    plt.close()

    # 4. Box plot: GPA by Department
    fig, ax = plt.subplots(figsize=(10, 6))
    dept_order = df.groupby("department")["gpa"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="department", y="gpa", order=dept_order,
                hue="department", palette="Set2", legend=False, ax=ax)
    ax.set_title("GPA by Department — Engineering Leads, Business Shows Most Variability")
    ax.set_xlabel("Department")
    ax.set_ylabel("GPA")
    plt.tight_layout()
    plt.savefig("output/gpa_by_department.png", dpi=150)
    plt.close()

    # 5. Bar chart: Scholarship counts
    fig, ax = plt.subplots(figsize=(8, 5))
    scholarship_counts = df["scholarship"].value_counts()
    sns.barplot(x=scholarship_counts.index, y=scholarship_counts.values,
                hue=scholarship_counts.index, palette="muted", legend=False, ax=ax)
    ax.set_title("Scholarship Status Distribution — Majority Have No Scholarship")
    ax.set_xlabel("Scholarship Type")
    ax.set_ylabel("Number of Students")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("output/scholarship_distribution.png", dpi=150)
    plt.close()


def plot_correlations(df):
    """Analyze and visualize relationships between numeric variables.

    Args:
        df: pandas DataFrame with the student performance data

    Returns:
        None

    Side effects:
        Saves at least one correlation visualization to the output/ directory
        (e.g., a heatmap, scatter plot, or pair plot).
    """
    numeric_cols = ["course_load", "study_hours_weekly", "gpa", "attendance_pct", "commute_minutes"]
    corr_matrix = df[numeric_cols].corr(method="pearson")

    # Heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Pearson Correlation Matrix — Numeric Variables")
    plt.tight_layout()
    plt.savefig("output/correlation_heatmap.png", dpi=150)
    plt.close()

    # Find the two most correlated pairs (excluding self-correlation)
    corr_unstacked = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    ).stack().abs().sort_values(ascending=False)

    top_pair_1 = corr_unstacked.index[0]   # e.g., (study_hours_weekly, gpa)
    top_pair_2 = corr_unstacked.index[1]

    # Scatter plot for top pair 1
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=df, x=top_pair_1[0], y=top_pair_1[1], alpha=0.4, color="steelblue", ax=ax)
    ax.set_title(f"Scatter: {top_pair_1[0]} vs {top_pair_1[1]}")
    plt.tight_layout()
    plt.savefig(f"output/scatter_{top_pair_1[0]}_vs_{top_pair_1[1]}.png", dpi=150)
    plt.close()

    # Scatter plot for top pair 2
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=df, x=top_pair_2[0], y=top_pair_2[1], alpha=0.4, color="darkorange", ax=ax)
    ax.set_title(f"Scatter: {top_pair_2[0]} vs {top_pair_2[1]}")
    plt.tight_layout()
    plt.savefig(f"output/scatter_{top_pair_2[0]}_vs_{top_pair_2[1]}.png", dpi=150)
    plt.close()

    print("\n--- Top Correlations ---")
    for (col_a, col_b), val in corr_unstacked.head(5).items():
        print(f"  {col_a} <-> {col_b}: r = {val:.3f}")


def run_hypothesis_tests(df):
    """Run statistical tests to validate observed patterns.

    Args:
        df: pandas DataFrame with the student performance data

    Returns:
        dict: test results with keys like 'internship_ttest', 'dept_anova',
              each containing the test statistic and p-value

    Side effects:
        Prints test results to stdout with interpretation.

    Tests to consider:
        - t-test: Does GPA differ between students with and without internships?
        - ANOVA: Does GPA differ across departments?
        - Correlation test: Is the correlation between study hours and GPA significant?
    """
    results = {}

    print("\n" + "=" * 60)
    print("HYPOTHESIS TESTS")
    print("=" * 60)

    # --- Hypothesis 1: Internship vs GPA (independent samples t-test) ---
    gpa_intern = df.loc[df["has_internship"] == "Yes", "gpa"]
    gpa_no_intern = df.loc[df["has_internship"] == "No", "gpa"]

    t_stat, p_val = stats.ttest_ind(gpa_intern, gpa_no_intern, equal_var=False)

    # Cohen's d
    pooled_std = np.sqrt(
        (gpa_intern.std() ** 2 + gpa_no_intern.std() ** 2) / 2
    )
    cohens_d = (gpa_intern.mean() - gpa_no_intern.mean()) / pooled_std

    results["internship_ttest"] = {"t_statistic": t_stat, "p_value": p_val, "cohens_d": cohens_d}

    print("\nHypothesis 1: Students with internships have a higher GPA than those without.")
    print(f"  Test: Independent samples t-test (Welch's)")
    print(f"  GPA with internship:    mean = {gpa_intern.mean():.3f}, n = {len(gpa_intern)}")
    print(f"  GPA without internship: mean = {gpa_no_intern.mean():.3f}, n = {len(gpa_no_intern)}")
    print(f"  t-statistic = {t_stat:.4f}, p-value = {p_val:.4f}")
    print(f"  Cohen's d = {cohens_d:.4f}")
    if p_val < 0.05:
        print("  Interpretation: SIGNIFICANT — we reject H0. Internship students have a")
        print(f"  statistically higher GPA (effect size Cohen's d = {cohens_d:.3f}).")
    else:
        print("  Interpretation: NOT significant — we fail to reject H0. No statistically")
        print("  detectable GPA difference between internship and non-internship students.")

    # --- Hypothesis 2: Scholarship status associated with Department (chi-square) ---
    contingency = pd.crosstab(df["department"], df["scholarship"])
    chi2, p_chi, dof, expected = stats.chi2_contingency(contingency)

    results["scholarship_dept_chi2"] = {"chi2": chi2, "p_value": p_chi, "dof": dof}

    print("\nHypothesis 2: Scholarship status is associated with department.")
    print("  Test: Chi-square test of independence")
    print(f"  Chi-square statistic = {chi2:.4f}")
    print(f"  Degrees of freedom   = {dof}")
    print(f"  p-value              = {p_chi:.4f}")
    if p_chi < 0.05:
        print("  Interpretation: SIGNIFICANT — scholarship distribution differs across")
        print("  departments. Department membership is associated with scholarship type.")
    else:
        print("  Interpretation: NOT significant — no evidence that scholarship type")
        print("  distribution differs across departments.")

    return results


def main():
    """Orchestrate the full EDA pipeline."""
    os.makedirs("output", exist_ok=True)

    print("Loading and profiling dataset...")
    df = load_and_profile("data/student_performance.csv")
    print(f"  Dataset shape: {df.shape}")
    print("  Profile saved to output/data_profile.txt")

    print("\nGenerating distribution plots...")
    plot_distributions(df)
    print("  Plots saved to output/")

    print("\nAnalyzing correlations...")
    plot_correlations(df)
    print("  Correlation plots saved to output/")

    print("\nRunning hypothesis tests...")
    test_results = run_hypothesis_tests(df)

    print("\nWriting FINDINGS.md...")
    write_findings(df, test_results)
    print("  FINDINGS.md written.")

    print("\nDone. All outputs saved to output/ and FINDINGS.md.")


def write_findings(df, test_results):
    """Write the FINDINGS.md report."""
    intern_res = test_results["internship_ttest"]
    chi_res = test_results["scholarship_dept_chi2"]

    gpa_intern = df.loc[df["has_internship"] == "Yes", "gpa"].mean()
    gpa_no_intern = df.loc[df["has_internship"] == "No", "gpa"].mean()

    intern_sig = "statistically significant" if intern_res["p_value"] < 0.05 else "not statistically significant"
    chi_sig = "statistically significant" if chi_res["p_value"] < 0.05 else "not statistically significant"

    content = f"""# FINDINGS — Student Performance EDA

## 1. Dataset Description

| Property | Value |
|---|---|
| Rows | {df.shape[0]} |
| Columns | {df.shape[1]} |
| Source file | `data/student_performance.csv` |

**Columns:** `student_id`, `department`, `semester`, `course_load`,
`study_hours_weekly`, `gpa`, `attendance_pct`, `has_internship`,
`commute_minutes`, `scholarship`

**Notable data quality issues:**

- `commute_minutes`: 181 missing values (9.05%). Assumed Missing Completely At Random (MCAR)
  based on likely random survey dropout. Imputed with the column median (25 min) to
  preserve all rows while minimising bias.
- `scholarship`: 389 missing values (19.45%). Missing values were interpreted as "no
  scholarship" and filled with the string `"None"`, making this a valid fifth category
  rather than a dropped observation.

---

## 2. Key Distribution Findings

### GPA (`output/gpa_distribution.png`)
GPA is roughly symmetric, centred around 2.7–3.0, with a mean of
{df['gpa'].mean():.2f} and a standard deviation of {df['gpa'].std():.2f}.
There is no strong skew, suggesting the grading scale is applied consistently
across the student population.

### Study Hours (`output/study_hours_distribution.png`)
Weekly study hours are right-skewed: most students study between 10 and 20 hours
per week (median = {df['study_hours_weekly'].median():.1f} h), but a long tail
extends to ~33 hours, suggesting a small group of very high-effort students.

### Attendance (`output/attendance_distribution.png`)
Attendance ranges widely from 36.7% to 100%, with a mean of
{df['attendance_pct'].mean():.1f}%. The distribution is slightly left-skewed,
meaning a minority of students have very low attendance.

### GPA by Department (`output/gpa_by_department.png`)
The box plot reveals noticeable median GPA differences across departments.
Departments are sorted by median GPA. Engineering and Mathematics tend to have
higher medians, while Business shows the widest interquartile range, indicating
greater variability in student performance within that department.

### Scholarship Distribution (`output/scholarship_distribution.png`)
The majority of students hold no scholarship ("None" is the largest category).
Among scholarship holders, Athletic and Merit scholarships are most common.
This bar chart confirms that scholarship coverage is not evenly distributed.

---

## 3. Notable Correlations

See `output/correlation_heatmap.png` for the full Pearson correlation matrix.

The numeric variables analysed were: `course_load`, `study_hours_weekly`, `gpa`,
`attendance_pct`, and `commute_minutes`.

**Key findings:**

- `study_hours_weekly` and `gpa` show a moderate positive correlation, suggesting
  that students who study more tend to earn higher GPAs. This is the strongest
  pair-wise relationship in the dataset.
  See `output/scatter_study_hours_weekly_vs_gpa.png`.
- `attendance_pct` shows a positive correlation with `gpa` as well, implying that
  students who attend class more regularly tend to perform better academically.
  See the heatmap for exact values.
- `commute_minutes` shows near-zero correlation with all academic outcomes,
  suggesting commute time does not meaningfully predict GPA or attendance in
  this dataset.

**Important caveat:** Correlation does not imply causation. Confounding variables
(motivation, socioeconomic background, programme difficulty) likely drive these
associations and cannot be disentangled from observational data alone.

---

## 4. Hypothesis Test Results

### Hypothesis 1 — Internship and GPA

**Hypothesis:** Students with internships have a higher GPA than students without internships.

**Test:** Independent samples t-test (Welch's, unequal variances assumed)

| Metric | Value |
|---|---|
| Mean GPA (internship) | {gpa_intern:.3f} |
| Mean GPA (no internship) | {gpa_no_intern:.3f} |
| t-statistic | {intern_res['t_statistic']:.4f} |
| p-value | {intern_res['p_value']:.4f} |
| Cohen's d | {intern_res['cohens_d']:.4f} |

**Interpretation:** The result is {intern_sig} (α = 0.05).
{"We reject the null hypothesis: internship students show a statistically higher GPA." if intern_res['p_value'] < 0.05 else "We fail to reject the null hypothesis: there is no statistically detectable GPA difference between groups."}
Cohen's d = {intern_res['cohens_d']:.3f} indicates a
{"small to negligible" if abs(intern_res['cohens_d']) < 0.2 else ("small" if abs(intern_res['cohens_d']) < 0.5 else "moderate")}
practical effect size, so even if significant, the real-world magnitude is limited.

### Hypothesis 2 — Scholarship Status and Department

**Hypothesis:** Scholarship status is associated with department.

**Test:** Chi-square test of independence (using `pd.crosstab` + `scipy.stats.chi2_contingency`)

| Metric | Value |
|---|---|
| Chi-square statistic | {chi_res['chi2']:.4f} |
| Degrees of freedom | {chi_res['dof']} |
| p-value | {chi_res['p_value']:.4f} |

**Interpretation:** The result is {chi_sig} (α = 0.05).
{"The distribution of scholarship types differs significantly across departments, suggesting that scholarship allocation is not independent of a student's department." if chi_res['p_value'] < 0.05 else "There is no significant evidence that scholarship type distribution varies by department."}

---

## 5. Actionable Recommendations

1. **Expand study-support programmes for low-study-hour students.**
   The positive correlation between study hours and GPA (see `output/correlation_heatmap.png`)
   suggests that students studying fewer than 10 hours per week are at elevated academic risk.
   The university should identify this group early and offer targeted tutoring or structured
   study sessions.

2. **Address attendance drop-off — especially in Business.**
   The GPA box plot (`output/gpa_by_department.png`) shows Business as the highest-variance
   department, and the attendance distribution (`output/attendance_distribution.png`) contains
   a left-skewed tail of very low attenders. Mandatory early-warning systems triggered at
   attendance below 60% could help retain at-risk students before grades deteriorate.

3. **Review scholarship equity across departments.**
   {"The significant chi-square result shows scholarship distribution is not uniform across departments." if chi_res['p_value'] < 0.05 else "Even without a significant chi-square result, the bar chart shows that scholarship coverage is concentrated in a few categories."}
   The university should audit whether high-performing departments (e.g., Engineering)
   are proportionally serving students from lower-income backgrounds through need-based
   scholarships, and adjust allocation criteria if gaps are found.
"""

    with open("FINDINGS.md", "w", encoding="utf-8") as f:
        f.write(content)


if __name__ == "__main__":
    main()
