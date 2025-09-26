# Lesson 1 – Logistic Regression & K-Nearest Neighbor (KNN)

## Logistic Regression
- Supervised learning algorithm used for **classification**.
- Predicts a **categorical** dependent variable by estimating **probabilities** using the **sigmoid (logistic) function**.
- Types:
  - **Binary** (two outcomes, e.g., Yes/No)
  - **Multinomial** (3+ unordered outcomes)
  - **Ordinal** (3+ ordered outcomes)
- Key assumptions:
  - Target must be binary (for binary LR)
  - No multicollinearity
  - Large sample size recommended

## K-Nearest Neighbor (KNN)
- Supervised learning algorithm for **classification & regression**.
- Classifies a data point based on the **majority class of its K nearest neighbors**.
- Non-parametric and a **lazy learner** (stores data, predicts on demand).
- Choosing K:
  - Small K → sensitive to noise
  - Large K → smoother decision boundary


