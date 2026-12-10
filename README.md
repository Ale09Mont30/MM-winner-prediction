# 🏀 March Madness Winner Prediction (NCAA & WNCAA)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange?logo=scikitlearn&logoColor=white)
![Competition](https://img.shields.io/badge/Kaggle-March%20Machine%20Learning%20Mania%202026-20BEFF?logo=kaggle&logoColor=white)

A Machine Learning pipeline built to predict pairwise matchup win probabilities for the **2026 NCAA Men's and Women's Basketball Tournaments** (March madness).

---

## 📌 Project Overview

Tournament basketball outcomes are highly volatile, making calibrated probability estimation far more valuable than simple binary classification. This project frames the problem as **Probabilistic Binary Classification** ($P \in [0, 1]$), estimating the probability that `TeamA` defeats `TeamB` (`Season_TeamA_TeamB`) and optimizing directly against **Log Loss (Cross-Entropy Loss)**.

### Key Highlights
* **Unified Men's & Women's Pipeline:** Integrates 40 seasons of Men's data (1985–2025) and 27 seasons of Women's data (1998–2025).
* **Bias-Free Symmetric Framing:** Pairs every historical tournament match in both directions (`TeamA vs. TeamB` and `TeamB vs. TeamA`), achieving an exact 50/50 target class balance and eliminating positional bias.
* **Leakage-Free Preprocessing & Search:** Encapsulates scaling, optional dimensionality reduction, and hyperparameter tuning inside Scikit-Learn `Pipeline` and `RandomizedSearchCV`.

---

## 📂 Repository Structure

```text
MM-winner-prediction/
├── data/
│   ├── MRegularSeasonCompactResults.csv    # Men's historical regular season results
│   ├── WRegularSeasonCompactResults.csv    # Women's historical regular season results
│   ├── MNCAATourneyCompactResults.csv      # Men's historical NCAA tournament results
│   ├── WNCAATourneyCompactResults.csv      # Women's historical NCAA tournament results
│   ├── MNCAATourneySeeds.csv               # Men's historical tournament seeds
│   ├── WNCAATourneySeeds.csv               # Women's historical tournament seeds
│   └── SampleSubmissionStage2.csv          # 2026 Stage 2 matchup template
├── MM_Winner_Prediction.ipynb              # Main end-to-end Jupyter/Colab notebook
├── requirements.txt                        # Python dependencies
└── README.md                               # Project documentation
```

---

## 🛠️ Methodology & Pipeline

### 1. Data Integration & Feature Engineering
Regular-season game logs are aggregated per team and season to compute historical strength indicators, then combined with tournament seedings to build pairwise differential features:
* **`SeedDiff`**: Difference in numerical tournament seed (`SeedA - SeedB`).
* **`WinRatioDiff`**: Difference in regular-season win percentage (`TeamARatio - TeamBRatio`).
* **`PointDiffDiff`**: Difference in average seasonal point differential (`TeamAPointDiff - TeamBPointDiff`).
* **Individual Team Metrics**: `TeamARatio`, `TeamBRatio`, `TeamAPointDiff`, and `TeamBPointDiff`.

### 2. Exploratory Data Analysis (EDA)
* Verified zero missing values across all merged training and Stage 2 test matrices using `missingno`.
* Analyzed offensive vs. defensive efficiency across tournament seeds, confirming strong monotonic domain trends (higher seeds consistently exhibit higher scoring margins) and bell-shaped feature distributions suitable for `StandardScaler`.

### 3. Model Selection & Hyperparameter Tuning
Using **5-Fold Cross-Validation** (`RandomizedSearchCV`, 30 iterations) optimized on `neg_log_loss`, the pipeline explores multiple configurations:
* **Preprocessing:** `StandardScaler` via `ColumnTransformer`.
* **Dimensionality Reduction:** Full feature passthrough vs. `PCA` (`n_components` $\in \{0.7, 0.9\}$).
* **Classifiers:**
  * `LogisticRegression` ($L_1$ and $L_2$ regularization via `saga` solver)
  * `RandomForestClassifier` (tuned over `n_estimators`, `max_depth`, `min_samples_leaf`)
  * `KNeighborsClassifier` (tuned over `n_neighbors` and distance weighting)

### 4. Diagnostics & Submission
* **Bias-Variance Analysis:** Evaluated sample efficiency via **Learning Curves** and hyperparameter sensitivity via dynamic **Validation Curves**.
* **Inference:** Generates calibrated probabilities for all Stage 2 tournament pairings and exports the final competition file (`submission.csv`).

---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Ale09Mont30/MM-winner-prediction.git](https://github.com/Ale09Mont30/MM-winner-prediction.git)
   cd MM-winner-prediction
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the notebook:**
   Open `MM_Winner_Prediction.ipynb` in Jupyter Notebook, VS Code, or Google Colab and run all cells. All CSV datasets are automatically fetched from this repository.

---

## 👤 Author

**Alessandro Montini**  
GitHub: [@Ale09Mont30](https://github.com/Ale09Mont30)
