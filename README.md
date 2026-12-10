# 🏀 March Madness Winner Prediction (NCAA & WNCAA)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange?logo=scikitlearn&logoColor=white)
![Competition](https://img.shields.io/badge/Kaggle-March%20Machine%20Learning%20Mania%202026-20BEFF?logo=kaggle&logoColor=white)

A Machine Learning pipeline built to predict pairwise matchup win probabilities for the **2026 NCAA Men's and Women's Basketball Tournaments** (March madness).

---

## 📌 Project Overview

Tournament basketball outcomes are highly volatile, making calibrated probability estimation far more valuable than simple binary classification. This project frames the problem as **Probabilistic Binary Classification** ($P \in [0, 1]$), estimating the probability that 'TeamA' defeats 'TeamB' ('Season_TeamA_TeamB') and optimizing directly against **Log Loss (Cross-Entropy Loss)**
