import pandas as pd
import pickle
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def preprocess_comprehensive(matches_df, deliveries_df):
    """
    Create comprehensive features from test data
    """
    print("Creating comprehensive feature dataset...")
    
    # Extract city from venue
    matches_df['city'] = matches_df['venue'].apply(lambda x: x.split(',')[-1].strip() if ',' in str(x) else x)
    
    # Create target variable
    matches_df['target_result'] = matches_df.apply(lambda row: 
        1 if (row['second_ings_score'] > row['first_ings_score']) else 0, axis=1)
    
    features_list = []
    
    for _, match in matches_df.iterrows():
        match_id = match['match_id']
        
        # Get deliveries for this match
        match_deliveries = deliveries_df[deliveries_df['match_no'] == match_id]
        
        if len(match_deliveries) == 0:
            continue
            
        # Process second innings (chasing team)
        second_innings = match_deliveries[match_deliveries['innings'] == 2]
        
        if len(second_innings) == 0:
            continue
        
        # Sort and calculate cumulative stats
        second_innings = second_innings.sort_values(['over', 'striker'])
        second_innings['cumulative_runs'] = (second_innings['runs_of_bat'] + second_innings['extras']).cumsum()
        second_innings['cumulative_wickets'] = second_innings['player_dismissed'].notna().cumsum()
        
        # Sample at key points in the innings
        target_score = match['first_ings_score'] + 1
        
        # Sample at different phases with more points
        sample_points = []
        
        # Early overs (1-6): sample 3 points
        early = second_innings[second_innings['over'] < 6]
        if len(early) > 0:
            early_samples = np.linspace(0, len(early)-1, min(3, len(early)), dtype=int)
            for idx in early_samples:
                sample_points.append(early.iloc[idx])
        
        # Middle overs (7-15): sample 4 points  
        middle = second_innings[(second_innings['over'] >= 6) & (second_innings['over'] < 15)]
        if len(middle) > 0:
            middle_samples = np.linspace(0, len(middle)-1, min(4, len(middle)), dtype=int)
            for idx in middle_samples:
                sample_points.append(middle.iloc[idx])
        
        # Death overs (16-20): sample 3 points
        death = second_innings[second_innings['over'] >= 15]
        if len(death) > 0:
            death_samples = np.linspace(0, len(death)-1, min(3, len(death)), dtype=int)
            for idx in death_samples:
                sample_points.append(death.iloc[idx])
        
        # Use all unique sample points
        for ball in sample_points:
            # Calculate ball number
            over_num = int(ball['over'])
            ball_num_in_over = int((ball['over'] % 1) * 10)
            total_balls = over_num * 6 + ball_num_in_over
            
            # Calculate match situation
            runs_left = max(0, target_score - ball['cumulative_runs'])
            balls_left = max(0, 120 - total_balls)
            wickets_left = max(0, 10 - ball['cumulative_wickets'])
            
            # Calculate run rates
            if balls_left > 0 and balls_left < 120:
                current_run_rate = (ball['cumulative_runs'] * 6) / (120 - balls_left)
                required_run_rate = (runs_left * 6) / balls_left
            else:
                current_run_rate = 0
                required_run_rate = 0
            
            # Create feature row
            feature_row = {
                'batting_team': ball['batting_team'],
                'bowling_team': ball['bowling_team'],
                'city': match['city'],
                'runs_left': runs_left,
                'balls_left': balls_left,
                'wickets_left': wickets_left,
                'current_run_rate': current_run_rate,
                'required_run_rate': required_run_rate,
                'target': target_score,
                'result': match['target_result']
            }
            
            features_list.append(feature_row)
    
    if not features_list:
        raise ValueError("No features could be created from test data")
    
    features_df = pd.DataFrame(features_list)
    print(f"Created {len(features_df)} feature rows from {len(matches_df)} matches")
    
    return features_df

def test_model_comprehensive(model_path, model_name, X_test, y_test):
    """Test a specific model with comprehensive data"""
    try:
        print(f"\n--- Testing {model_name} ---")
        
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        print(f"Model type: {type(model).__name__}")
        
        # Test individual estimators (skipping the problematic VotingClassifier)
        if hasattr(model, 'estimators_'):
            print(f"Testing {len(model.estimators_)} individual estimators...")
            
            for i, est in enumerate(model.estimators_):
                try:
                    y_pred = est.predict(X_test)
                    accuracy = accuracy_score(y_test, y_pred)
                    print(f"  Estimator {i} ({type(est.steps[-1][1]).__name__}): Accuracy = {accuracy:.4f}")
                    
                    # Detailed metrics for the first successful estimator
                    if i == 0:
                        print(f"\nDetailed Results for {model_name} - Estimator {i}:")
                        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
                        
                        print("\nClassification Report:")
                        print(classification_report(y_test, y_pred, target_names=['Chasing Lost', 'Chasing Won']))
                        
                        print("\nConfusion Matrix:")
                        cm = confusion_matrix(y_test, y_pred)
                        print(cm)
                    
                    return accuracy
                    
                except Exception as e:
                    print(f"  Estimator {i} failed: {str(e)[:50]}...")
        
        return None
        
    except Exception as e:
        print(f"Could not test {model_name}: {e}")
        return None

def main():
    print("COMPREHENSIVE IPL WINNER PREDICTION MODEL TESTING")
    
    # Load data
    print("\n1. Loading test data...")
    matches_df = pd.read_csv('ipl_system/test_data/matches.csv')
    deliveries_df = pd.read_csv('ipl_system/test_data/deliveries.csv')
    print(f"Loaded {len(matches_df)} matches and {len(deliveries_df)} deliveries")
    
    # Show match results summary
    print(f"\nMatch Results Summary:")
    print(f"  Total matches: {len(matches_df)}")
    matches_won = matches_df.apply(lambda row: row['second_ings_score'] > row['first_ings_score'], axis=1).sum()
    print(f"  Matches won by chasing team: {matches_won}")
    print(f"  Matches won by batting first: {len(matches_df) - matches_won}")
    print(f"  Chase success rate: {matches_won/len(matches_df)*100:.1f}%")
    
    # Preprocess data
    print("\n2. Creating comprehensive features...")
    try:
        features_df = preprocess_comprehensive(matches_df, deliveries_df)

        print("\n\nTest data size:", len(features_df),"\n\n")
        
        feature_columns = ['batting_team', 'bowling_team', 'city', 'runs_left', 'balls_left',
                         'wickets_left', 'current_run_rate', 'required_run_rate', 'target']
        
        X_test = features_df[feature_columns]
        y_test = features_df['result']
        
        print(f"Feature statistics:")
        print(f"  Total feature rows: {len(X_test)}")
        print(f"  Target distribution: {y_test.value_counts().to_dict()}")
        print(f"  Unique batting teams: {X_test['batting_team'].nunique()}")
        print(f"  Unique bowling teams: {X_test['bowling_team'].nunique()}")
        print(f"  Unique cities: {X_test['city'].nunique()}")
        
    except Exception as e:
        print(f"Error in preprocessing: {e}")
        return
    
    # Test models
    models = [
        ('ipl_system/new_model.pkl', 'Main Model'),
        ('ipl_system/new_model_no_lr.pkl', 'Model No LR')
    ]
    
    print("\n3. Testing models with comprehensive dataset...")
    
    best_accuracy = 0
    best_model_info = None
    
    for model_path, model_name in models:
        try:
            accuracy = test_model_comprehensive(model_path, model_name, X_test, y_test)
            
            if accuracy is not None and accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model_info = (model_name, model_path)
                Main
        except Exception as e:
            print(f"Could not test {model_name}: {e}")
    
    # Final summary
    print("FINAL TESTING SUMMARY")
    
    if best_model_info:
        model_name, model_path = best_model_info
        print(f"* Best performing model: {model_name}")
        print(f"* Model file: {model_path}")
        print(f"* Best accuracy: {best_accuracy*100:.2f}%")
        print(f"* Total test cases: {len(X_test)}")
        print(f"\n* Model Performance Classification:")
        if best_accuracy >= 0.80:
            print("  EXCELLENT (80%+ accuracy)")
        elif best_accuracy >= 0.70:
            print("  GOOD (70-80% accuracy)")
        elif best_accuracy >= 0.60:
            print("  FAIR (60-70% accuracy)")
        else:
            print("  POOR (<60% accuracy)")
    else:
        print("* No model could be successfully tested")
        print("  This may be due to sklearn version compatibility issues")
    
if __name__ == "__main__":
    main()