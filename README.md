# 😴 Sleep Health & Lifestyle — Machine Learning Project

## 📌 Project Description

This project predicts a person's **Quality of Sleep** based on their lifestyle,
health, and daily-habit features. It is a **supervised regression** problem.

The work goes through the full machine learning pipeline:

- Exploratory Data Analysis (EDA)
- Data cleaning & validation
- Feature engineering (creating new features)
- Encoding categorical variables
- Training and comparing **multiple regression models**
- Evaluating model quality and interpreting the results

---

## 📁 Dataset Overview

The original dataset contains **374 observations** and **13 features**.
After removing duplicate rows, **~132 unique observations** remain.

**Target variable:** `Quality of Sleep` (numeric, scale 4–9)

### 🔢 Numerical Features
`Age`, `Sleep Duration`, `Quality of Sleep`, `Physical Activity Level`,
`Stress Level`, `Heart Rate`, `Daily Steps`

### 🏷 Categorical Features
`Person ID`, `Gender`, `Occupation`, `BMI Category`, `Blood Pressure`,
`Sleep Disorder`

---

## 🔍 Exploratory Data Analysis

- Inspected data structure with `head()`, `info()`, `shape`, `describe()`.
- Visualized the distribution of sleep duration (histogram) and stress level (countplot).
- Used a boxplot to show how sleep duration changes with stress level.
- Used a scatter plot for physical activity vs. sleep duration.
- Built a **correlation heatmap** of the numerical features.

---

## 🧹 Data Cleaning

- Checked missing values → only `Sleep Disorder` had nulls.
- These nulls do **not** mean missing data — they mean the person has **no** sleep
  disorder, so they were replaced with `"None"`.
- Removed **duplicate rows** (ignoring `Person ID`).
- Validated value ranges (sleep duration, age) → no illogical values found.

---

## 🛠 Feature Engineering

New features were created to give the models more useful signal:

| New Feature | Description |
|---|---|
| `Systolic` / `Diastolic` | Blood Pressure ("126/83") split into two numeric columns |
| `Age Group` | Age binned into Young / Middle-aged / Senior |
| `Sleep Quality Category` | Good Sleep (≥ 6 h) vs Poor Sleep (< 6 h) |
| `Sleep Deficit` | How many hours below 7 h the person sleeps (0 if enough) |
| `High Stress` | Flag for stress level ≥ 7 |

Categorical features were converted to numeric using **one-hot encoding**.
`Person ID` was dropped (no predictive value) and the original text `Blood Pressure`
column was dropped after being split into `Systolic` / `Diastolic`.

---

## 🤖 Models & Methodology

The data was split into **80% training / 20% testing**, and features were
**standardized** (StandardScaler). The following models were trained on the same
data and compared:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

Evaluation metrics: **RMSE**, **MAE**, and **R²**.

---

## 📊 Results

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Random Forest | 0.29 | 0.09 | **0.944** |
| Linear Regression | 0.30 | 0.22 | 0.940 |
| Gradient Boosting | 0.30 | 0.09 | 0.940 |
| Ridge | 0.30 | 0.22 | 0.939 |
| Decision Tree | 0.39 | 0.08 | 0.901 |
| Lasso | 0.42 | 0.35 | 0.882 |

### Correlation with the target (`Quality of Sleep`)

| Feature | Correlation |
|---|---|
| Stress Level | **-0.88** |
| Sleep Duration | **0.87** |
| Heart Rate | -0.66 |
| Age | 0.49 |
| Physical Activity Level | 0.29 |

---

## 🧠 Key Findings & Conclusions

**1. The features genuinely predict sleep quality.**
Unlike a "leakage" situation, here several features have a meaningful relationship
with the target. Sleep quality is higher when **stress is low** and **sleep duration
is long** — these are the two strongest predictors.

**2. Why the models performed the way they did.**
- **Random Forest** was the best model, but **Linear Regression** was almost as good.
  This means the relationship is mostly **linear**, so complex models gave little
  extra advantage.
- **Lasso** was the weakest model: its strong L1 regularization (alpha = 0.1) shrank
  the coefficients too much and removed useful features.
- **Decision Tree** was slightly weaker because a single tree is less stable and
  more prone to overfitting than ensembles or regularized linear models.

**3. Small dataset caveat.**
After removing duplicates, only ~132 rows remain, so the test set is small (~27
rows). The metrics are good but may be slightly unstable due to the limited data.

**Main takeaway:** stress level and sleep duration are the dominant drivers of sleep
quality in this dataset, and a simple linear model already captures most of the
signal.

---

## 🛠 Tools & Libraries

- Python
- pandas, numpy
- matplotlib, seaborn
- scikit-learn

---

## 📂 Repository Structure

- `Project.ipynb` — full notebook (EDA → cleaning → feature engineering → modeling → results)
- `Sleep_health_and_lifestyle_dataset.csv` — dataset
- `README.md` — project documentation
