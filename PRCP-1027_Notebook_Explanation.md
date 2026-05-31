# PRCP-1027 Notebook Explanation Guide

This document explains every cell in `PRCP-1027_Skin_Disorder_Prediction.ipynb` in plain language.

---

## Big Picture

This project predicts **which of 6 skin diseases** a patient has using:

- **Clinical signs** (what the doctor sees on the skin)
- **Histopathology** (what is seen under a microscope from a biopsy)
- **Age**

### Notebook flow

```
Load data → Explore & analyze → Clean & prepare → Train 7 ML models → Compare models → Doctor suggestions
```

### Disease class mapping

| Class | Disease |
|-------|---------|
| 1 | Psoriasis |
| 2 | Seborrheic dermatitis |
| 3 | Lichen planus |
| 4 | Pityriasis rosea |
| 5 | Chronic dermatitis |
| 6 | Pityriasis rubra pilaris |

### Feature value scale

Most features use values **0 to 3**:

- **0** = not present
- **1** = mild
- **2** = moderate
- **3** = severe / maximum

`family_history` is special: **0** = no family history, **1** = family history present.

---

## Cell-by-Cell Explanation

The notebook has **29 cells** (Cell 0 to Cell 28).

- **Markdown cells** = text explanations (no code runs)
- **Code cells** = Python code that produces tables and charts

---

### Cell 0 — Title & Introduction (Markdown)

**Purpose:** Cover page of the project.

**Contents:**
- Project name and domain (Healthcare)
- List of all 5 deliverables (Tasks 1–3, Model Comparison, Challenges Report)
- Table mapping class numbers 1–6 to disease names

**Why it matters:** Whenever you see `class = 3`, it means **Lichen planus**, not just "category 3".

---

### Cell 1 — Import Libraries & Setup (Code)

**Purpose:** Load all tools needed for the rest of the notebook.

| Code | Meaning |
|------|---------|
| `import pandas as pd` | Work with table/CSV data |
| `import matplotlib`, `seaborn` | Create charts and graphs |
| `from sklearn...` | Machine learning tools |
| `warnings.filterwarnings('ignore')` | Hide warning messages |
| `%matplotlib inline` | Show charts inside the notebook |
| `RANDOM_STATE = 42` | Fixed random seed for repeatable results |
| `DATA_PATH` | Path to the dataset file |
| `CLASS_NAMES` | Maps class number → disease name |
| `CLINICAL_FEATURES` | List of 11 doctor-observed symptoms |
| `HISTO_FEATURES` | List of 22 biopsy/microscope features |

**Output:** `Libraries loaded successfully.`

---

### Cell 2 — Task 1 Header (Markdown)

**Purpose:** Starts **Task 1: Complete Data Analysis Report**.

**Describes the dataset:**
- 34 input features + 1 target (`class`)
- 11 clinical features (values 0–3; family history 0/1)
- 22 histopathological features (values 0–3)
- Age (continuous number)
- class (1 to 6 = disease category)

---

### Cell 3 — Load Dataset & Basic Overview (Code)

**Purpose:** First look at the raw data.

**What it does:**
1. Reads CSV into a table called `df` (dataframe)
2. Cleans column names
3. Shows dataset shape (e.g. 366 rows, 35 columns)
4. Shows first 5 rows
5. Shows data types for each column
6. Shows basic statistics (min, max, mean, etc.)

---

### Cell 4 — Missing Values Check (Code)

**Purpose:** Find incomplete data before modeling.

**What it does:**
1. Converts `Age` to numeric (`?` becomes missing/NaN)
2. Counts missing values in every column
3. Shows only columns with missing data

**Expected finding:** Only **Age** has missing values — **8 patients** have unknown age.

---

### Cell 5 — Target Class Distribution (Code)

**Purpose:** Analyze how many patients belong to each disease class.

**What it does:**
1. Counts patients per class (1–6)
2. Converts counts to percentages
3. Draws a bar chart (count per disease)
4. Draws a pie chart (percentage per disease)

**Key insight:** Class 6 (Pityriasis rubra pilaris) has the **fewest samples** (~20 patients). This is **class imbalance** — some diseases appear much more often than others.

---

### Cell 6 — Clinical Features Analysis (Code)

**Purpose:** Study the 11 clinical symptoms observed during examination.

**What it does:**
1. Computes average severity of each clinical feature
2. Draws a bar chart of those averages
3. Groups by disease class and shows average clinical values per disease

**Example reading:** If psoriasis has high `scalp_involvement` on average, that symptom helps distinguish psoriasis from other diseases.

---

### Cell 7 — Histopathological Features Analysis (Code)

**Purpose:** Study the 22 biopsy/microscope features.

**What it does:**
1. Bar chart of top 15 histopathological features by average severity
2. Table of top 10 histo features broken down by disease

**Key insight:** Biopsy features often separate diseases better than surface symptoms alone.

---

### Cell 8 — Age Analysis (Code)

**Purpose:** Understand age patterns in the dataset.

**What it does:**
1. Histogram of patient ages (distribution)
2. Bar chart of mean age for each disease class
3. Prints age range, mean age, and median age

**Why:** Some skin diseases are more common at certain ages.

---

### Cell 9 — Correlation Analysis (Code)

**Purpose:** Find which features are most related to each other and to the disease class.

**What it does:**
1. Builds a correlation matrix
2. Draws a heatmap (red = positive correlation, blue = negative)
3. Lists top 15 features most correlated with disease class

**Simple meaning:**
- High correlation with `class` → feature helps predict the disease
- High correlation between two features → they often appear together (possibly redundant)

---

### Cell 10 — Feature Value Distribution (Code)

**Purpose:** Show how often severity values 0, 1, 2, 3 appear.

**What it does:**
- Left chart: all clinical feature values combined
- Right chart: all histopathological values combined

**Why:** Shows whether most symptoms are absent (0) or severe (3).

---

### Cell 11 — Task 1 Summary (Markdown)

**Purpose:** Written summary of findings from Cells 3–10.

**Key findings:**
- 366 patient records
- 8 missing Age values
- Class 6 is the minority class (~5.5%)
- All diseases share erythema and scaling (hard to distinguish clinically)
- Histopathology helps more than some clinical signs alone
- Age varies by disease type

---

### Cell 12 — Preprocessing Explanation (Markdown)

**Purpose:** Explains steps before machine learning.

1. Fix missing Age (fill with median)
2. Split into **X** (inputs) and **y** (target/class)
3. Scale features using StandardScaler
4. 80/20 train-test split with stratification (preserve class proportions)

---

### Cell 13 — Preprocessing Code (Code)

**Purpose:** Prepare data for model training.

| Step | What happens | Purpose |
|------|--------------|---------|
| 1 | `X = df.drop('class')` | Features = everything except disease label |
| 2 | `y = df['class']` | Target = disease label |
| 3 | `SimpleImputer(median)` | Fill missing Age with median age |
| 4 | `train_test_split(..., stratify=y)` | 80% train, 20% test, balanced classes |
| 5 | `StandardScaler` | Normalize feature scales |

**Creates:**
- `X_train`, `X_test` — feature data
- `y_train`, `y_test` — true labels
- `X_train_scaled`, `X_test_scaled` — scaled versions for some models

---

### Cell 14 — Task 2 Header (Markdown)

**Purpose:** Starts **Task 2: Predictive Modeling**.

**Lists 7 models:**
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. SVM (Support Vector Machine)
5. KNN (K-Nearest Neighbors)
6. Gradient Boosting
7. Naive Bayes

**Metrics used:** Accuracy, Precision, Recall, F1-Score.

---

### Cell 15 — Train All 7 Models (Code)

**Purpose:** Train and evaluate every model on the test set.

**Process for each model:**
1. Train on training data
2. Predict on test data
3. Calculate Accuracy, Precision, Recall, F1-Score
4. Store results in a comparison table

**Metrics explained:**

| Metric | Simple meaning |
|--------|----------------|
| **Accuracy** | Overall % of correct predictions |
| **Precision** | When model says "class X", how often is it right? |
| **Recall** | Of all true class X patients, how many did the model find? |
| **F1-Score** | Balance of precision and recall (main ranking metric) |

**Note:** Logistic Regression, SVM, KNN, and Naive Bayes use **scaled** data. Tree-based models use **raw** data.

---

### Cell 16 — Cross-Validation (Code)

**Purpose:** Extra reliability check for the top 4 models.

**What it does:**
- Splits training data into 5 folds
- Trains and tests 5 times
- Reports mean F1 and standard deviation

**Why:** One test split can be lucky or unlucky. Cross-validation gives a more trustworthy score.

---

### Cell 17 — Model Comparison Report Header (Markdown)

**Purpose:** Introduces the Model Comparison Report section.

**Primary metric:** Weighted F1-score (accounts for class imbalance fairly).

---

### Cell 18 — Visual Model Comparison (Code)

**Purpose:** Chart-based comparison of all models.

**What it does:**
1. Grouped bar chart — Accuracy, Precision, Recall, F1 for each model
2. Horizontal bar chart — models ranked by F1-Score
3. Prints the best model name and its scores

---

### Cell 19 — Best Model Confusion Matrix (Code)

**Purpose:** Deep dive into the top-performing model.

**Confusion matrix:**
- Rows = actual disease
- Columns = predicted disease
- Diagonal = correct predictions
- Off-diagonal = mistakes

**Classification report:** Precision, recall, and F1 **per disease class**.

---

### Cell 20 — All Models Confusion Matrices (Code)

**Purpose:** Compare prediction errors across all 7 models.

**What it does:** Shows confusion matrices for every model in a 3×3 grid of heatmaps.

**Why:** See which models confuse which disease pairs most often.

---

### Cell 21 — Feature Importance (Code)

**Purpose:** Show which features matter most for prediction (Random Forest).

**What it does:**
1. Extracts `feature_importances_` from Random Forest
2. Bar chart of top 20 features
3. Table of top 10 features

**Why:** In healthcare, knowing **why** a prediction was made is as important as the prediction itself.

---

### Cell 22 — Production Recommendation (Markdown)

**Purpose:** Written recommendation for which model to deploy.

**Recommended model:** **Random Forest**

**Reasons:**
- High accuracy and F1-score
- Handles mixed feature types (0–3 + age)
- Provides feature importance (explainable)
- Handles class imbalance better than a single decision tree
- Stable in cross-validation

---

### Cell 23 — Challenges Report (Markdown)

**Purpose:** Documents data problems and how they were solved.

| Challenge | Solution |
|-----------|----------|
| Missing Age (8 records) | Median imputation |
| Class imbalance | Stratified split + weighted F1 |
| Similar symptoms across diseases | Ensemble models (Random Forest, Gradient Boosting) |
| 34 features | Feature importance + correlation analysis |
| Different scales (0–3 vs age) | StandardScaler for distance-based models |
| Small dataset (366 rows) | 5-fold cross-validation + held-out test set |

---

### Cell 24 — Task 3 Header (Markdown)

**Purpose:** Starts **Task 3: Suggestions for Doctors**.

**Goal:** Help doctors identify diseases early using patterns from the data and model.

---

### Cell 25 — Disease Signatures from Data (Code)

**Purpose:** Data-driven summary of what each disease looks like on average.

**What it does:**
1. Computes average feature values per disease class
2. For each disease, picks the top 5 highest features
3. Prints them as "disease signatures"

**Example output:**
```
Psoriasis:
  • scalp involvement: 2.10
  • knee and elbow involvement: 1.95
```

---

### Cell 26 — Clinical-Only vs Full Features (Code)

**Purpose:** Prove the value of biopsy data.

**Compares:**
1. **Clinical only** — 11 clinical features + Age (no biopsy)
2. **Full features** — all 34 features + Age (includes biopsy)

**Prints:** Accuracy for both and the improvement from adding biopsy features.

**Key message:** Histopathology significantly improves prediction accuracy.

---

### Cell 27 — Doctor Guidelines (Markdown)

**Purpose:** Practical clinical advice for each of the 6 diseases.

For each disease:
- **Look for** — clinical signs to check
- **Histopathology confirms** — biopsy findings
- **Early action** — what the doctor should do first

**General recommendations:**
1. Evaluate all 11 clinical features systematically
2. Use family history to narrow the differential
3. Do not rely on erythema/scaling alone
4. Order biopsy when the clinical picture is ambiguous
5. Consider patient age
6. Use ML as decision support, not a replacement for clinical judgment

---

### Cell 28 — Conclusion (Markdown)

**Purpose:** Final summary checklist.

Confirms all 5 project requirements are complete and restates that **Random Forest** is the recommended production model.

---

## Quick Reference: Tasks by Cell

| Section | Cells |
|---------|-------|
| Setup | 0, 1 |
| Task 1 — Data Analysis | 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 |
| Preprocessing | 12, 13 |
| Task 2 — ML Models | 14, 15, 16 |
| Model Comparison | 17, 18, 19, 20, 21, 22 |
| Challenges Report | 23 |
| Task 3 — Doctor Suggestions | 24, 25, 26, 27 |
| Conclusion | 28 |

---

## One-Line Summary of Each Code Cell

| Cell | Summary |
|------|---------|
| 1 | Load tools and define constants |
| 3 | Read CSV and show basic stats |
| 4 | Find missing values |
| 5 | Count patients per disease |
| 6 | Analyze clinical symptoms |
| 7 | Analyze biopsy features |
| 8 | Analyze age patterns |
| 9 | Find correlated features |
| 10 | Show 0–3 value frequency |
| 13 | Clean data and split train/test |
| 15 | Train 7 models and score them |
| 16 | Cross-validate top models |
| 18 | Chart model comparison |
| 19 | Confusion matrix for best model |
| 20 | Confusion matrices for all models |
| 21 | Most important features |
| 25 | Top features per disease |
| 26 | Compare with/without biopsy data |

---

## How to Use This Guide

1. Open `PRCP-1027_Skin_Disorder_Prediction.ipynb` in Jupyter.
2. Read this guide alongside the notebook — match each cell number.
3. Run cells one at a time to see the outputs described here.
4. Refer to the Quick Reference table when reviewing for your project submission.
