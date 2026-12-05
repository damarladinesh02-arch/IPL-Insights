# 🏏 IPL Insights — Win Probability Predictor & Player Analytics

An end-to-end machine learning project that predicts IPL match-winning probabilities and provides historical player performance analysis through an interactive Streamlit web application.

## Project Overview

IPL Insights combines machine learning, data analysis, feature engineering, application development and automation to create a comprehensive cricket analytics platform.

The application uses historical IPL ball-by-ball data from 2008 to 2025 to estimate winning probabilities based on current match situations and recent match momentum.

The project also includes a player analytics dashboard and reusable data processing pipelines designed to support future IPL seasons.

## Key Features

### Win Probability Predictor

- Predicts winning probabilities for batting and bowling teams.
- Supports ten IPL franchises.
- Calculates current and required run rates.
- Analyses recent match momentum.
- Identifies powerplay, middle and death overs.
- Displays dynamic team-specific probability bars.
- Handles completed matches and tied scores.
- Provides an interactive dark-themed interface.

### Player Analytics Dashboard

- Searchable player profiles.
- Career batting and bowling statistics.
- Batting average and strike rate.
- Bowling economy, average and strike rate.
- Boundary and dot ball percentages.
- Career runs and wickets progression.
- Season-wise performance visualizations.
- Recent player form across the latest five playing dates.
- Historical performance tables.

### Seasonal Update Pipeline

- Integration of compatible new IPL datasets.
- Match-level duplicate prevention.
- Dataset structure validation.
- Automatic backup creation.
- Automated player analytics regeneration.
- Reusable model retraining and evaluation.
- Manual approval before replacing existing model files.

## Dataset Information

| Attribute | Value |
|---|---:|
| Dataset Period | 2008–2025 |
| Original Delivery Records | 278,205 |
| Original Columns | 64 |
| Total Matches | 1,169 |
| Matches Used for Prediction | 1,124 |
| Prediction Delivery Records | 130,530 |
| Training Records | 104,303 |
| Testing Records | 26,227 |
| Selected Model Features | 17 |

The dataset contains historical IPL ball-by-ball records, match information, team details, batting and bowling statistics, venues and match outcomes.

## Machine Learning Methodology

The project was developed through the following stages:

1. Dataset collection and exploration.
2. Exploratory data analysis.
3. Data cleaning and preprocessing.
4. Standardization of historical team names.
5. Filtering eligible second-innings matches.
6. Historical player statistics generation.
7. Match situation feature engineering.
8. Recent match momentum feature engineering.
9. Chronological training, validation and testing splits.
10. Machine learning model development.
11. Model performance comparison.
12. Feature importance analysis.
13. Ablation study and feature selection.
14. Hyperparameter tuning.
15. Probability calibration assessment.
16. Final model evaluation.
17. Model serialization.
18. Streamlit application development.
19. Data processing and retraining automation.

## Models Evaluated

The following machine learning algorithms were implemented and evaluated:

- Logistic Regression
- Random Forest
- XGBoost

Random Forest was selected as the final algorithm based on its validation performance and probability estimation quality.

Multiple feature combinations were evaluated to determine whether additional player-specific features improved prediction performance.

The final combination of match situation and momentum features provided better probability evaluation metrics than the larger feature set.

## Final Model Configuration

| Hyperparameter | Value |
|---|---:|
| Algorithm | Random Forest |
| Number of Estimators | 200 |
| Maximum Depth | 12 |
| Minimum Samples per Leaf | 10 |
| Random State | 42 |
| Selected Features | 17 |

## Model Performance

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 79.97% |
| Log Loss | 0.4507 |
| Brier Score | 0.1451 |
| ROC-AUC | 0.8743 |

The final model was evaluated using chronologically separated historical match data.

- Training Matches: 899
- Testing Matches: 225
- Overlapping Matches: 0

Chronological splitting was used instead of random delivery-level splitting to reduce data leakage and better represent real-world prediction scenarios.

Accuracy is measured at the delivery level rather than the individual match level. The historical test set was also used during an earlier model experiment, so it is not a completely untouched independent evaluation.

## Selected Model Features

The final prediction model uses 17 input features.

### Categorical Features

- Batting team
- Bowling team
- Host city

### Match Situation Features

- Target runs
- Runs remaining
- Balls remaining
- Wickets remaining
- Current run rate
- Required run rate

### Match Momentum Features

- Runs scored in the last 12 balls
- Runs scored in the last 30 balls
- Wickets lost in the last 12 balls
- Wickets lost in the last 30 balls
- Run rate in the last 12 balls
- Run rate in the last 30 balls
- Required and current run rate difference
- Match phase

Historical player statistics, recent player form and current batting performance were also investigated during feature engineering.

The final model uses match situation and momentum features, while player-specific analytics are presented separately through the interactive dashboard.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data preprocessing and analysis |
| NumPy | Numerical calculations |
| Scikit-learn | Machine learning |
| XGBoost | Model experimentation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Interactive web application |
| Joblib | Model serialization |
| HTML & CSS | User interface customization |
| Jupyter Notebook | Research and experimentation |
| VS Code | Application and script development |

## What I Learned

Building IPL Insights helped me understand the complete lifecycle of a machine learning project, from working with raw data to developing a functional and maintainable application.

### Data Analysis and Preprocessing

- Working with large real-world datasets containing over 278,000 records.
- Understanding the structure of ball-by-ball cricket data.
- Handling missing values and inconsistent categorical values.
- Standardizing historical team names.
- Performing data aggregation, filtering, grouping and merging using Pandas.
- Identifying unsuitable records and selecting relevant data for machine learning.
- Understanding the importance of data quality in model performance.

### Machine Learning

- Understanding and implementing Logistic Regression, Random Forest and XGBoost.
- Comparing different machine learning algorithms.
- Understanding the purpose of training, validation and testing datasets.
- Understanding overfitting and model generalization.
- Reducing data leakage using chronological and match-level data separation.
- Building reusable preprocessing and machine learning pipelines.
- Understanding categorical encoding, missing value imputation and feature scaling.
- Evaluating models using Accuracy, Log Loss, Brier Score and ROC-AUC.
- Understanding the difference between classification accuracy and probability prediction quality.
- Performing hyperparameter tuning.
- Selecting a suitable model based on experimental results.
- Assessing probability calibration.
- Saving and loading trained machine learning models.

### Feature Engineering

- Transforming raw cricket records into meaningful predictive features.
- Calculating current and required run rates.
- Generating pre-delivery match situations to avoid using future information.
- Developing match momentum features using recent deliveries.
- Calculating historical batting and bowling statistics.
- Implementing cumulative statistics and rolling-window calculations.
- Calculating recent player form without using future match information.
- Understanding feature importance.
- Performing ablation studies to evaluate different feature combinations.
- Understanding why adding more features does not necessarily improve model performance.

One of my most important observations was that a smaller, well-selected feature set can provide better prediction quality than a larger and more complex feature set.

### Application Development

- Developing interactive web applications using Streamlit.
- Integrating trained machine learning models into a working application.
- Designing interactive input forms and prediction interfaces.
- Creating batting and bowling analytics dashboards.
- Developing interactive charts and statistical visualizations.
- Customizing application appearance using HTML and CSS.
- Implementing dynamic team-specific probability visualizations.
- Handling user input validation and completed match scenarios.
- Organizing a multipage application.

### Automation and Model Maintenance

- Developing reusable Python scripts instead of manually repeating notebook calculations.
- Implementing dataset structure validation.
- Preventing duplicate match integration.
- Creating automated backup mechanisms.
- Regenerating player analytics from updated historical data.
- Building reusable model retraining pipelines.
- Verifying that automated scripts reproduce original experimental results.
- Understanding the importance of model evaluation before replacement.
- Managing project dependencies using requirements.txt.
- Organizing a maintainable project structure.

### Problem-Solving and Debugging

- Identifying and resolving Python errors.
- Debugging indentation, data processing and application rendering issues.
- Resolving package and environment-related problems.
- Testing individual components before integrating them.
- Validating calculations against previously generated results.
- Making technical decisions based on evidence rather than assumptions.
- Breaking a complex project into smaller, manageable development stages.

Overall, this project strengthened my understanding of applied machine learning, data science, software development and automation. It helped me move beyond theoretical concepts and understand how different technologies work together in a complete real-world application.

## Project Architecture

The project follows a structured machine learning workflow:

**Historical IPL Data → Data Preprocessing → Feature Engineering → Model Training → Model Evaluation → Model Serialization → Streamlit Application**

The player analytics pipeline independently processes historical records to generate career statistics, recent form and seasonal performance data.

## Project Structure

```text
IPL-Win-Predictor/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── daily_batting.csv
│   ├── daily_bowling.csv
│   ├── recent_batting.csv
│   └── recent_bowling.csv
│
├── models/
│   ├── ipl_win_predictor.joblib
│   └── selected_features.joblib
│
├── pages/
│   └── 1_Player_Analytics.py
│
├── Backups/
├── Updates/
│
├── app.py
├── update_data.py
├── update_analytics.py
├── retrain_model.py
├── IPL_Predictor.ipynb
├── ipl.csv
├── requirements.txt
├── .gitignore
└── README.md
```

### Important Files

| File | Description |
|---|---|
| app.py | Main win probability prediction application |
| 1_Player_Analytics.py | Player analytics dashboard |
| IPL_Predictor.ipynb | Complete machine learning experimentation |
| update_data.py | Historical dataset update mechanism |
| update_analytics.py | Automated player analytics regeneration |
| retrain_model.py | Automated model retraining and evaluation |
| ipl_win_predictor.joblib | Trained Random Forest pipeline |
| selected_features.joblib | Selected model input features |
| config.toml | Application theme configuration |
| requirements.txt | Python package dependencies |
| .gitignore | Files excluded from version control |

## Installation and Setup

### 1. Open the Project

Download or clone the repository and open the project folder in VS Code.

### 2. Install Required Dependencies

```bash
python -m pip install -r requirements.txt
```

The project was developed using Python 3.14. Using compatible Python and library versions is recommended when loading the serialized model.

### 3. Launch the Application

```bash
python -m streamlit run app.py
```

The application will open in your default web browser.

The trained model files and processed analytics CSV files must be available in their respective directories.

The original raw dataset is required for notebook experiments, analytics regeneration and model retraining, but not for running the existing application.

## How to Use

### Win Probability Predictor

1. Select the batting team.
2. Select the bowling team.
3. Select the host city.
4. Enter the target score.
5. Enter the current score.
6. Enter wickets lost.
7. Enter completed overs and additional balls.
8. Enter recent match momentum information.
9. Click Predict Win Probability.

The application calculates the current match situation and displays the estimated winning probability of both teams.

### Player Analytics Dashboard

1. Navigate to the Player Analytics page.
2. Search for a player.
3. Select Batting Analytics or Bowling Analytics.
4. Explore career statistics.
5. Analyse season-wise performance.
6. View recent player form and historical performances.

## Seasonal Dataset Updates

The project is designed to support future IPL seasons without rebuilding the entire application.

A compatible ball-by-ball dataset containing complete matches, consistent match identifiers and matching column definitions is required.

Place the new dataset inside:

```text
Updates/new_ipl_data.csv
```

Create the Updates folder if it does not already exist.

### Step 1: Update Historical Data

```bash
python update_data.py
```

This script validates the incoming dataset, identifies new matches, prevents duplicate match integration and creates a backup before applying an approved update.

### Step 2: Regenerate Player Analytics

Preview the regenerated analytics:

```bash
python update_analytics.py
```

After reviewing the results, apply the changes:

```bash
python update_analytics.py --apply
```

This regenerates all four player analytics CSV files using the updated historical dataset.

### Step 3: Retrain the Model

Train and evaluate a candidate model:

```bash
python retrain_model.py
```

After evaluating the candidate model and verifying deployment compatibility, an approved replacement can be saved using:

```bash
python retrain_model.py --apply
```

The existing model is backed up before replacement.

Model retraining is optional when updating player statistics. A newly trained model should only be deployed after reviewing its performance on suitable evaluation data.

### Step 4: Restart the Application

```bash
python -m streamlit run app.py
```

The application will load the updated analytics and approved model files.

Displayed model evaluation information should also be updated whenever a new model is deployed.

## Testing and Validation

The following tests were performed during project development:

- Missing value analysis.
- Data preprocessing validation.
- Match-level chronological splitting.
- Training and testing overlap verification.
- Model feature validation.
- Duplicate match prevention.
- Missing update file handling.
- Invalid dataset rejection.
- Simulated new match integration.
- Dataset backup creation.
- Backup integrity verification.
- Player analytics reproducibility.
- Model retraining reproducibility.
- Prediction functionality testing.
- Player dashboard functionality testing.
- User interface testing.

The automated player analytics pipeline successfully reproduced the original analytics datasets.

The automated model retraining pipeline also reproduced the original model evaluation metrics to their reported precision.

Genuine new-season dataset compatibility, model replacement and cross-platform deployment remain to be fully verified.

## Current Scope

- Win probability predictions focus on standard 20-over second-innings run chases.
- Match information is entered manually, and player analytics are based on available historical IPL data.
- Future seasonal updates are supported through reusable data processing and model retraining pipelines, subject to dataset compatibility and evaluation.

## Future Enhancements

- Integration of live cricket scores.
- Real-time win probability tracking.
- Automatic seasonal dataset retrieval.
- Player comparison dashboard.
- Advanced team and venue analytics.
- Continuous model performance monitoring.
- Extension of historical data to upcoming IPL seasons.

## About This Project

IPL Insights is a personal end-to-end machine learning project developed to gain practical experience in data science, predictive modelling, application development and automation.

The project began as a simple IPL win probability predictor and evolved into a comprehensive cricket analytics platform with advanced feature engineering, player performance analytics and reusable seasonal update pipelines.

Throughout its development, my focus was not only on building a working application but also on understanding the reasoning behind each technical decision, learning from experimental results and improving the maintainability of the system.

## Acknowledgements

This project was inspired by the CampusX IPL Win Predictor tutorial:

https://youtu.be/Ok_zkfWC0gI

The original concept was extended through advanced match momentum features, historical player statistics, model comparison, feature selection, hyperparameter tuning, interactive dashboards and automated seasonal update pipelines.

The project uses historical IPL ball-by-ball data obtained from Kaggle. Dataset redistribution is subject to the original dataset's licensing terms.

---

**IPL Insights — Machine Learning & Cricket Analytics**

Built with Python, Machine Learning and a passion for cricket.
## Live Application

[Launch IPL Insights](https://ipl-insights-cezpabcmkpxfwrswrbvefi.streamlit.app/)