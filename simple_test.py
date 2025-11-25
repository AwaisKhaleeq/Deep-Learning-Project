"""
Simple test - Data preprocessing and visualization only
"""

import sys
import os
sys.path.append('src')

import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Download NLT K data first
import nltk
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    pass

print("="*70)
print(" SIMPLE TEST - DATA PREPROCESSING")
print("="*70)

# Load dataset
print("\n1. Loading dataset...")
df = pd.read_csv('archive/mtsamples.csv')
print(f"Dataset loaded: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Basic statistics
print(f"\nMissing values:")
print(df.isnull().sum())

print(f"\nMedical specialties (top 10):")
print(df['medical_specialty'].value_counts().head(10))

print(f"\nTotal unique medical specialties: {df['medical_specialty'].nunique()}")

# Sample transcription
print(f"\nSample transcription:")
print(df['transcription'].iloc[0][:500] + "...")

print("\n" + "="*70)
print(" DATA LOADING SUCCESSFUL!")
print("="*70)
print("\nData is ready for processing.")
print("Full implementation includes:")
print("  - 5 ML Classifiers (SVM, DT, RF, NB, XGBoost)")
print("  - 3 Deep Learning Models (CNN, LSTM, BERT)")
print("  - Comprehensive visualizations")
print("  - Performance metrics and comparison")
