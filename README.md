# 🎯 Smart Recruitment Assistant

**Predicting which trained candidates are most likely to look for a new job — turning a recruitment/training pipeline into a data-driven decision-support tool.**

---

## 📌 Project Objective

Companies that train candidates in data-science skills need to know **which of those candidates are actually looking to change jobs**, so recruiters can focus outreach on the candidates most likely to convert. This project builds a machine learning classifier that predicts, from a candidate's demographic and professional profile, the probability that they are seeking a new job (`target = 1`) versus staying with their current employer (`target = 0`).

## 💼 Business / Problem Statement

Recruitment teams often contact large pools of candidates with low, undirected response rates. Being able to **rank candidates by their probability of being job-seekers** lets a company:

- Prioritize outreach toward high-probability candidates
- Reduce wasted recruiter time on low-probability candidates
- Understand *which candidate attributes* (education, experience, company type, training hours, etc.) are associated with job-change intent

This is framed as a **binary classification problem**, with special attention to catching as many true job-seekers as possible (**Recall** for the positive class), not just overall accuracy.

---

## 📊 Dataset Overview

| Property | Value |
|---|---|
| Source file | `aug_train.csv` |
| Rows (candidates) | 19,158 |
| Columns (raw) | 14 |
| Target variable | `target` (1 = looking for job change, 0 = not looking) |
| Features after one-hot encoding | 176 |

### Column / Feature Explanation

| Column | Description |
|---|---|
| `enrollee_id` | Unique candidate identifier (dropped before modeling) |
| `city` | City code of the candidate |
| `city_development_index` | Development index of the candidate's city |
| `gender` | Candidate gender |
| `relevent_experience` | Whether the candidate has relevant experience |
| `enrolled_university` | Type of university enrollment (if any) |
| `education_level` | Highest education level |
| `major_discipline` | Discipline of study |
| `experience` | Years of professional experience |
| `company_size` | Size of current employer |
| `company_type` | Type of current employer |
| `last_new_job` | Years since candidate's last job change |
| `training_hours` | Hours of training completed |
| `target` | **Label** — 1 = looking for a new job, 0 = not looking |

### 🎯 Target Variable

`target` is binary and **imbalanced** — the notebook's model results (support of 3,596 vs 1,194 in the test set) show the negative class (staying) outweighs the positive class (job-seeking) roughly 3:1.

---

## 🛠️ Technologies & Libraries Used

| Category | Tools |
|---|---|
| Language | Python 3 |
| Data handling | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| Machine Learning | `scikit-learn` (`LogisticRegression`, `RandomForestClassifier`, `OneHotEncoder`, `train_test_split`, metrics module) |
| Environment | Jupyter / Google Colab notebook |

---

## 🔄 Project Workflow

```
Raw Data (aug_train.csv)
        │
        ▼
Data Cleaning (missing-value imputation)
        │
        ▼
Categorical Encoding (One-Hot Encoding)
        │
        ▼
Train / Test Split (75% / 25%, stratified)
        │
        ▼
Model Training (Logistic Regression, Random Forest)
        │
        ▼
Model Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix)
        │
        ▼
Feature Importance & Candidate Insights
        │
        ▼
Candidate Ranking by Predicted Probability
```

---

## 🧹 Data Cleaning

Missing values were present in 8 of the 14 raw columns:

| Column | Missing Values |
|---|---|
| `gender` | 4,508 |
| `enrolled_university` | 386 |
| `education_level` | 460 |
| `major_discipline` | 2,813 |
| `experience` | 65 |
| `company_size` | 5,938 |
| `company_type` | 6,140 |
| `last_new_job` | 423 |

**Treatment:** All missing categorical values were imputed with the **mode** of their column. `company_size` (originally a text range such as `"50-99"`) was mapped to a representative numeric value (e.g. `"<10"` → 5, `"50-99"` → 75, `"10000+"` → 10000), then mode-imputed and cast to `int`. After this step, the dataset had **zero missing values**.

---

## 🔍 Exploratory Data Analysis (EDA)

Key patterns discovered by grouping the target rate across candidate attributes:

| Education Level | Job-Change Rate |
|---|---|
| Graduate | 27.8% |
| Masters | 21.4% |
| High School | 19.5% |
| Phd | 14.0% |
| Primary School | 13.3% |

| Relevant Experience | Job-Change Rate |
|---|---|
| No relevant experience | 33.8% |
| Has relevant experience | 21.5% |

| Company Type | Job-Change Rate |
|---|---|
| Pvt Ltd | 26.1% |
| Other | 24.0% |
| Early Stage Startup | 23.5% |
| Public Sector | 22.0% |
| NGO | 18.6% |
| Funded Startup | 14.0% |

Training hours, by contrast, showed **little variation** in job-change rate across buckets (25.1%–25.9%) — more training hours did **not** strongly correlate with job-change intent in this dataset.

**Decision made because of this:** candidates with **Graduate-level education** and **no relevant experience** are the group most worth prioritizing for outreach, while `training_hours` is a weak standalone signal.

---

## ⚙️ Data Preprocessing & Feature Engineering

- **Encoding:** `OneHotEncoder` applied to 8 categorical columns (`city`, `relevent_experience`, `enrolled_university`, `education_level`, `major_discipline`, `experience`, `last_new_job`, `company_type`), producing 176 total model features.
- **Dropped columns:** `target`, `gender`, `enrollee_id`, and the original (pre-encoding) categorical columns were dropped from the feature matrix `X`.
- **Scaling:** No numerical scaling was applied (see *Challenges* below — this affected Logistic Regression convergence).
- **No explicit feature-selection step** was performed; all 176 encoded features were fed into both models.

---

## ✂️ Train/Test Split

- 75% train / 25% test
- `stratify=Y` used to preserve the class ratio in both sets
- `random_state=42` for reproducibility
- Resulting test set: 4,790 candidates (3,596 negative / 1,194 positive)

---

## 🤖 Machine Learning Models

| Model | Key Hyperparameters |
|---|---|
| **Logistic Regression** | `max_iter=2000`, `class_weight='balanced'`, `random_state=42` |
| **Random Forest Classifier** | `n_estimators=300`, `max_depth=12`, `min_samples_split=10`, `min_samples_leaf=4`, `class_weight='balanced'`, `random_state=42` |

Both models used `class_weight='balanced'` to counter the ~3:1 class imbalance.

---

## 📈 Model Evaluation Metrics

| Model | Accuracy | Precision (class 1) | Recall (class 1) | F1-Score (class 1) |
|---|---|---|---|---|
| Logistic Regression | 73.4% | 0.48 | 0.66 | 0.55 |
| **Random Forest** | **76.3%** | **0.52** | 0.64 | **0.58** |

> **Note:** ROC-AUC was **not computed** in the source notebook — this is listed as a future improvement rather than invented here.

---

## 🏆 Model Comparison & Best Model

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **Random Forest** | 0.7635 | 0.5207 | 0.6432 | **0.5755** |
| Logistic Regression | 0.7344 | 0.4765 | 0.6633 | 0.5546 |

**Random Forest was selected as the best model** — it has the highest F1-score (0.5755) and the highest accuracy and precision, while its recall (0.64) remains close to Logistic Regression's (0.66). Given the business goal of ranking/prioritizing candidates rather than a hard yes/no cutoff, this balance of precision and recall was judged preferable.

---

## 💡 Key Findings

- **`city_development_index`** is by far the strongest predictor (importance ≈ 0.27), followed by the specific city dummy `city_21` (≈ 0.18) and `company_size` (≈ 0.08).
- University enrollment status, relevant experience, and education level (Graduate) are the next most influential groups of features.
- Candidates with **no relevant experience** and **Graduate-level education** show the highest observed job-change rates.
- `training_hours` has low predictive importance and low variation in target rate across bins.

## 🚧 Challenges & Solutions

| Challenge | Solution / Status |
|---|---|
| Logistic Regression failed to converge (`ConvergenceWarning`) | `max_iter` was raised to 2000; the underlying cause (unscaled one-hot + numeric features) is flagged as a future fix (add `StandardScaler`) |
| Class imbalance (~74% vs ~26%) | `class_weight='balanced'` used in both models |
| High-cardinality `city` column inflates one-hot dimensionality (176 total features, many are single-city dummies) | Noted as a future improvement — target/frequency encoding recommended |
| `company_size` stored as text ranges | Manually mapped to representative numeric midpoints before imputation |

## 🔮 Future Improvements

- Add feature scaling (`StandardScaler`) for Logistic Regression
- Try target/frequency encoding for the high-cardinality `city` feature instead of one-hot
- Hyperparameter tuning via `GridSearchCV` / `RandomizedSearchCV` for Random Forest
- Add ROC-AUC and Precision-Recall curves for threshold selection
- Try gradient-boosted models (XGBoost, LightGBM)
- Build an interactive dashboard for recruiters (see *Proposed Dashboard* below)
- Cross-validation instead of a single train/test split

---

## 📁 Project Structure

```
Smart_Recruitment_Assistant/
│
├── Smart_Recruitment_Assistant_final.ipynb   # Main notebook (data → model → insights)
├── aug_train.csv                             # Raw candidate dataset (not included in repo)
├── README.md                                 # This file
└── reports/
    ├── Technical_Report.docx
    └── Presentation.pptx
```

## ▶️ How to Run the Project

1. Install dependencies: `pip install pandas numpy scikit-learn matplotlib seaborn`
2. Place `aug_train.csv` in the working directory
3. Run the notebook `Smart_Recruitment_Assistant_final.ipynb` top to bottom
4. Review printed metrics, confusion matrices, and the candidate ranking table at the end

---

## ✅ Conclusion

This project builds an end-to-end pipeline — from raw HR/recruitment data to a working classifier — that estimates how likely a trained candidate is to be actively job-seeking. The **Random Forest model** (F1 = 0.5755, Accuracy = 76.3%) outperformed Logistic Regression and was selected as the final model. `city_development_index`, city identity, company size, and education/experience fields are the strongest signals. The model's outputs — including the ranked candidate list by predicted probability — are intended as **decision-support** for recruiters, with final decisions remaining subject to human review.
