"""
Quick test script to verify implementation without BERT (faster execution)
"""

import sys
sys.path.append('src')

from data_preprocessing import load_and_split_data
from ml_classifiers import MLClassifierPipeline
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print(" QUICK TEST - ML CLASSIFIERS ONLY")
print("="*70)

# Step 1: Load data
print("\n1. Loading and preprocessing data...")
data = load_and_split_data('archive/mtsamples.csv')
preprocessor = data['preprocessor']

# Step 2: Create TF-IDF features
print("\n2. Creating TF-IDF features...")
X_train_tfidf, X_test_tfidf = preprocessor.create_tfidf_features(
    data['X_train'],
    data['X_test']
)

# Step 3: Train ML classifiers
print("\n3. Training ML classifiers...")
ml_pipeline = MLClassifierPipeline()
results = ml_pipeline.train_and_evaluate_all(
    X_train_tfidf,
    X_test_tfidf,
    data['y_train'],
    data['y_test']
)

# Step 4: Display results
print("\n" + "="*70)
print(" RESULTS")
print("="*70)
results_table = ml_pipeline.create_results_table()
print(results_table.to_string(index=False))

print("\n" + "="*70)
print(" TEST COMPLETE!")
print("="*70)
print("\nFor full pipeline with CNN, LSTM and visualizations, run: python main.py")
