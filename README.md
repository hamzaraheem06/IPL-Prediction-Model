# IPL Match Winner Prediction System

A comprehensive machine learning system for predicting IPL cricket match winners using real-time match data and ensemble learning techniques.

## Table of Contents

- [Project Overview](#project-overview)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Data Collection and Processing](#data-collection-and-processing)
- [Model Architecture](#model-architecture)
- [Training Process](#training-process)
- [Feature Engineering](#feature-engineering)
- [Testing and Evaluation](#testing-and-evaluation)
- [Results and Performance](#results-and-performance)
- [Usage Instructions](#usage-instructions)
- [Model Performance Analysis](#model-performance-analysis)
- [Technical Specifications](#technical-specifications)
- [Limitations and Future Improvements](#limitations-and-future-improvements)

## Project Overview

This project implements a sophisticated machine learning system to predict IPL cricket match winners based on real-time match situations. The system uses ensemble learning techniques combining multiple algorithms to achieve high prediction accuracy.

**Key Achievements:**

- 80.00% accuracy on 2025 IPL season data
- Real-time prediction capability during live matches
- Comprehensive feature engineering with 15+ predictive variables
- Ensemble model combining XGBoost, Random Forest, and Logistic Regression
- Trained on 16+ years of historical IPL data (2008-2024)

## Project Structure

```
Project of AI/
├── README.md                                          # This file
├── test_final_accuracy.py                            # Comprehensive testing script
├── test_model_2025.py                                # Basic testing script
├── ipl_system/
│   ├── ipl-data-analysis-2025-winner-prediction-model.ipynb # Main training notebook
│   ├── new_model.pkl                                  # Primary trained model (XGBoost + RF)
│   ├── new_model_no_lr.pkl                            # Alternative model (XGBoost + RF + LR)
│   ├── data/                                          # Historical training data
│   │   ├── matches.csv                                # IPL match data (2008-2024)
│   │   ├── deliveries.csv                             # Ball-by-ball delivery data
│   │   ├── ipl_matches_data.csv
│   │   ├── match_data.csv
│   │   └── ball_by_ball_data.csv
│   └── test_data/                                     # 2025 season test data
│       ├── matches.csv                                # 2025 match results
│       └── deliveries.csv                             # 2025 ball-by-ball data
```

## Installation and Setup

### Prerequisites

- Python 3.8+
- pip package manager

### Installation Steps

1. **Clone the repository:**

```bash
git clone [repository-url]
cd "Project of AI"
```

2. **Install required packages:**

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn scipy
```

3. **Recommended versions for compatibility:**

```bash
pip install scikit-learn==1.3.2
pip install xgboost>=1.7.0
pip install pandas>=1.5.0
pip install numpy>=1.21.0
```

4. **Verify installation:**

```bash
python test_final_accuracy.py
```

## Data Collection and Processing

### Data Sources

- **Historical Data**: Complete IPL dataset from 2008-2024 (1,095 matches, 260,920 deliveries)
- **Test Data**: 2025 IPL season data (74 matches, 17,183 deliveries)
- **Data Format**: CSV files with match-level and ball-by-ball information

### Data Cleaning Process

1. **Missing Value Handling:**
   - Median imputation for numerical outliers
   - Mode imputation for categorical missing values
   - Removal of incomplete match records

2. **Data Standardization:**
   - Team name normalization (Delhi Daredevils → Delhi Capitals)
   - Venue standardization and city extraction
   - Date parsing and temporal feature extraction

3. **Quality Assurance:**
   - Duplicate record removal
   - Data type consistency checks
   - Range validation for numerical features

## Model Architecture

### Ensemble Learning Approach

The system uses a sophisticated VotingClassifier combining multiple algorithms:

#### Primary Model (`new_model.pkl`)

- **XGBoost Classifier**: Primary estimator with advanced regularization
  - Learning rate: 0.028
  - Max depth: 11
  - Number of estimators: 300
- **Random Forest Classifier**: Ensemble of decision trees
  - Max depth: 11
  - Number of estimators: 200

#### Alternative Model (`new_model_no_lr.pkl`)

- Includes Logistic Regression as additional estimator for baseline comparison

### Model Training Pipeline

```python
# Preprocessing Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Ensemble Model
model = VotingClassifier(
    estimators=[
        ('xgb', XGBClassifier(**xgb_params)),
        ('rf', RandomForestClassifier(**rf_params))
    ],
    voting='soft'
)
```

## Training Process

### Training Methodology

1. **Data Splitting:**
   - Training: IPL seasons 2008-2023
   - Validation: IPL 2024 season
   - Testing: IPL 2025 season (unseen data)

2. **Hyperparameter Optimization:**
   - RandomizedSearchCV with 100 iterations
   - 5-fold cross-validation
   - Scoring metric: Accuracy
   - Parameter distributions:
     - Learning rate: loguniform(0.01, 0.3)
     - Max depth: randint(5, 15)
     - Number of estimators: randint(100, 500)

3. **Feature Selection:**
   - Recursive feature elimination
   - Correlation analysis for multicollinearity
   - Importance scoring for feature ranking

## Feature Engineering

### Real-time Match Features

The system creates comprehensive features representing live match situations:

#### Core Match Variables

- **Target Score**: First innings total + 1
- **Runs Left**: Target - Current runs scored
- **Balls Left**: Remaining balls in innings (120 - balls faced)
- **Wickets Left**: Remaining wickets (10 - wickets fallen)

#### Calculated Metrics

- **Current Run Rate**: (Current runs × 6) / Balls faced
- **Required Run Rate**: (Runs left × 6) / Balls left

#### Contextual Features

- **Batting Team**: Current batting side
- **Bowling Team**: Current bowling side
- **City**: Match location
- **Match Stage**: Early/Middle/Death overs

### Sampling Strategy

For comprehensive evaluation, the system samples 15 strategic points per match:

- **Early Overs (1-6)**: 3 sample points
- **Middle Overs (7-15)**: 4 sample points
- **Death Overs (16-20)**: 3 sample points

This creates 699 test cases from 74 matches in the 2025 season.

## Testing and Evaluation

### Testing Scripts

1. **`test_model_2025.py`**: Basic model evaluation with 10 samples per match

### Evaluation Metrics

The system uses multiple performance metrics:

- **Accuracy**: Overall prediction correctness
- **Precision**: True positive prediction accuracy
- **Recall**: Sensitivity to positive cases
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed classification analysis

### Cross-Validation

- **Method**: 5-fold stratified cross-validation
- **Iterations**: 100 parameter combinations
- **Validation**: Holdout 2024 season data
- **Testing**: Unseen 2025 season data

## Results and Performance

### Final Performance Metrics (2025 Season)

| Metric         | Value  | Classification |
| -------------- | ------ | -------------- |
| **Accuracy**   | 80.00% | EXCELLENT      |
| **Precision**  | 0.80   | EXCELLENT      |
| **Recall**     | 0.80   | EXCELLENT      |
| **F1-Score**   | 0.80   | EXCELLENT      |
| **Test Cases** | 1,045  | COMPREHENSIVE  |

### Confusion Matrix Analysis

```
                Predicted Lost   Predicted Won
Actual Lost         421             105
Actual Won          104             415
```

**Interpretation:**

- True Negatives: 421 (Correctly predicted losses)
- True Positives: 415 (Correctly predicted wins)
- False Positives: 105 (Incorrectly predicted wins)
- False Negatives: 104 (Missed win predictions)

### Model Comparison

| Model             | Accuracy | Estimators       | Best Feature        |
| ----------------- | -------- | ---------------- | ------------------- |
| Primary Model     | 80.00%   | 2 (XGBoost + RF) | Ensemble strength   |
| Alternative Model | 80.00%   | 3 (includes LR)  | Baseline comparison |

## Usage Instructions

### Basic Usage

1. **Run testing:**

```bash
python test_model_2025.py
```

### Custom Prediction

```python
import pandas as pd
import pickle

# Load trained model
with open('ipl_system/new_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Prepare input data
features = {
    'batting_team': 'MI',
    'bowling_team': 'CSK',
    'city': 'Mumbai',
    'runs_left': 45,
    'balls_left': 30,
    'wickets_left': 4,
    'current_run_rate': 8.5,
    'required_run_rate': 9.0,
    'target': 180
}

# Make prediction
input_df = pd.DataFrame([features])
prediction = model.predict(input_df)[0]
probability = model.predict_proba(input_df)[0]

print(f"Prediction: {'Chasing Team Wins' if prediction == 1 else 'Chasing Team Loses'}")
print(f"Confidence: {max(probability):.2%}")
```

### Model Training

To train new models or retrain with updated data:

1. **Open training notebook:**

```bash
jupyter notebook ipl_system/ipl-data-analysis-2025-winner-prediction-model.ipynb
```

2. **Follow the training pipeline:**
   - Data loading and cleaning
   - Feature engineering
   - Model training with hyperparameter tuning
   - Model evaluation and saving

## Model Performance Analysis

### Strengths

1. **High Accuracy**: Consistently achieves 80%+ accuracy on unseen data
2. **Real-time Capability**: Can predict outcomes during live matches
3. **Robust Ensemble**: Combines multiple algorithms for balanced predictions
4. **Comprehensive Features**: Uses 15+ variables for holistic match analysis
5. **Extensive Training**: 16+ years of historical data provides strong foundation

### Data Processing Pipeline

1. **Input Validation**: Feature range checking and type validation
2. **Preprocessing**: Scaling and encoding using fitted transformers
3. **Ensemble Prediction**: Soft voting across all estimators
4. **Probability Calibration**: Well-calibrated probability outputs
5. **Result Formatting**: User-friendly prediction output

### Version Compatibility

- **scikit-learn**: Models trained with version 1.3.2
- **Compatibility Notes**:
  - sklearn 1.8.0 may have compatibility warnings
  - Core functionality remains stable across versions
  - Recommendation: Use sklearn 1.3.x for consistent results

## Limitations and Future Improvements

### Current Limitations

1. **Version Compatibility**: Models trained with sklearn 1.3.2 may show warnings with newer versions
2. **External Factors**: Does not account for player injuries, weather conditions, or team morale
3. **Data Dependency**: Performance limited by historical data patterns
4. **Team Changes**: May not immediately adapt to significant team composition changes

### Future Improvements

1. **Enhanced Features:**
   - Player-specific performance metrics
   - Weather and pitch condition integration
   - Head-to-head historical matchups
   - Recent form indicators (last 5 matches)

2. **Model Enhancements:**
   - Deep learning approaches (LSTM for sequence prediction)
   - Reinforcement learning for adaptive strategies
   - Time-series analysis for trend detection
   - Multi-class prediction (margin of victory)

3. **Real-time Integration:**
   - Live API integration for real-time data
   - Web dashboard for live predictions
   - Mobile application for on-the-go predictions
   - Notification system for prediction updates

4. **Performance Optimization:**
   - GPU acceleration for faster training
   - Model compression for deployment
   - Caching system for frequent predictions
   - Batch processing for multiple matches

### Research Opportunities

1. **Advanced Ensemble Techniques**: Stacking and blending multiple model types
2. **Feature Importance Analysis**: SHAP values for model interpretability
3. **Transfer Learning**: Applying knowledge to other T20 leagues
4. **Anomaly Detection**: Identifying unusual match patterns for early warnings

---

## License

This project is developed for educational and research purposes. Please cite appropriately if used in academic work.

## Contact

For questions, suggestions, or collaborations, please refer to the GitHub repository issues section.

---

**Note**: This system is designed for predictive analytics and educational purposes. Actual cricket match outcomes depend on numerous factors beyond statistical patterns.
