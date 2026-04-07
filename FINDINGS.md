# FINDINGS — Student Performance EDA

## 1. Dataset Description

| Property | Value |
|---|---|
| Rows | 2000 |
| Columns | 10 |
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
2.77 and a standard deviation of 0.43.
There is no strong skew, suggesting the grading scale is applied consistently
across the student population.

### Study Hours (`output/study_hours_distribution.png`)
Weekly study hours are right-skewed: most students study between 10 and 20 hours
per week (median = 14.9 h), but a long tail
extends to ~33 hours, suggesting a small group of very high-effort students.

### Attendance (`output/attendance_distribution.png`)
Attendance ranges widely from 36.7% to 100%, with a mean of
77.5%. The distribution is slightly left-skewed,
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
| Mean GPA (internship) | 2.983 |
| Mean GPA (no internship) | 2.701 |
| t-statistic | 14.2288 |
| p-value | 0.0000 |
| Cohen's d | 0.7061 |

**Interpretation:** The result is statistically significant (α = 0.05).
We reject the null hypothesis: internship students show a statistically higher GPA.
Cohen's d = 0.706 indicates a
moderate
practical effect size, so even if significant, the real-world magnitude is limited.

### Hypothesis 2 — Scholarship Status and Department

**Hypothesis:** Scholarship status is associated with department.

**Test:** Chi-square test of independence (using `pd.crosstab` + `scipy.stats.chi2_contingency`)

| Metric | Value |
|---|---|
| Chi-square statistic | 17.1358 |
| Degrees of freedom | 16 |
| p-value | 0.3769 |

**Interpretation:** The result is not statistically significant (α = 0.05).
There is no significant evidence that scholarship type distribution varies by department.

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
   Even without a significant chi-square result, the bar chart shows that scholarship coverage is concentrated in a few categories.
   The university should audit whether high-performing departments (e.g., Engineering)
   are proportionally serving students from lower-income backgrounds through need-based
   scholarships, and adjust allocation criteria if gaps are found.
