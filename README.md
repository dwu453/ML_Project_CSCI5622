# Pediatric Appendicitis Triage Prediction
The goal of this project was to determine which children suspected of appendicitis should be seen by a pediatric surgeon with limited operating room time. Each patient in the dataset was managed in one of three ways: primary surgical, secondary surgical, or conservative (treated without surgery). I combined the two surgical categories, so the models predict either surgical or conservative.

**Main result:** Gradient boosting reached 0.96 recall on held-out patients, compared with 0.68 for the Alvarado score on the same patients.

Derwin Wu

## Table of Contents
1. [Setup](#setup)
2. [Usage](#usage)
3. [Results](#results)
4. [Credits](#credits)
5. [Contact](#contact)
## Setup
Requires Python3 with `numpy`, `matplotlib`, `pandas`, `sklearn`.

```bash
pip install -r requirements.txt
```

## Usage
Run the cells in machine_learning_final_project.ipynb

### `machine_learning_final_project.ipynb` 
- Gradient boosting and logistic regression models
### `appendicitis_data.xlsx`
- Raw appendicitis data
### `data_processing.py`
- Code for imputing missing values in `appendicitis_data.xlsx`
### `explore.py`
- Code for exploring features

## Results
For the baseline, I used the Alvarado score, which estimates the likelihood of acute appendicitis. Patients scoring 7 or higher were predicted to need surgery.

### Models and Hyperparameters
I compared the baseline with two models: a logistic regression model with an elastic net penalty, and a gradient boosting tree. Both were tuned with stratified 5-fold cross-validation, choosing the hyperparameters with the highest average recall while keeping specificity at 0.8 or higher.

**Logistic Regression**

| Hyperparameter | Meaning | Values Tested | Chosen |
|---|---|---|---|
| `C` | Inverse regularization strength | 0.1, 1, 10 | 10 |
| `l1_ratio` | Share of the penalty that is lasso rather than ridge | 0.1, 0.5, 0.9 | 0.5 |
| Threshold | Lowest cutoff that keeps specificity at 0.8 or higher | – | 0.2 |

**Gradient Boosting Tree**

| Hyperparameter | Meaning | Values Tested | Chosen |
|---|---|---|---|
| `learning_rate` | How much each tree's contribution is shrunk | 0.05, 0.1 | 0.05 |
| `n_estimators` | Number of trees | 100, 300 | 100 |
| `max_depth` | Maximum depth of each tree | 3, 5 | 3 |
| Threshold | Lowest cutoff that keeps specificity at 0.8 or higher | – | 0.1 |

### Recall and Specificity

| Model | Recall | Specificity | Recall 95% CI | Patients |
|---|---|---|---|---|
| Alvarado score (baseline) | 0.679 | 0.624 | – | 146 (held-out test set) |
| Logistic regression | 0.887 | 0.839 | 0.804–0.965 | 146 (held-out test set) |
| **Gradient boosting tree** | **0.962** | **0.839** | 0.904–1.00 | 146 (held-out test set) |

### Top Features
<p align="center">
  <img src="results/top_features.png" alt="Top 15 logistic regression features" width="750">
</p>

Red bars push the prediction toward surgery, and blue bars push it toward treatment without surgery. The black lines are 95% confidence intervals.

## Credits
Marcinkevičs, R., Reis Wolfertstetter, P., Klimiene, U., Ozkan, E., Chin-Cheong, K., Paschke, A., Zerres, J., Denzinger, M., Niederberger, D., Wellmann, S., Knorr, C., & Vogt, J. E. (2023). *Regensburg Pediatric Appendicitis Dataset* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.7669442

## Contact
Feel free to reach out to me with any questions:
- Derwin Wu: dewu3316@colorado.edu
