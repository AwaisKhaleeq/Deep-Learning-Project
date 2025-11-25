"""
Main Execution Script for Medical Text Classification
Implements complete pipeline from the research paper:
1. Data loading and preprocessing
2. Visualization generation  
3. ML classifier training and evaluation
4. Deep learning model training (CNN, LSTM, BERT)
5. Results comparison and visualization
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append('src')

# Import custom modules
from data_preprocessing import MedicalTextPreprocessor, load_and_split_data
from visualizations import create_all_visualizations
from ml_classifiers import MLClassifierPipeline
from cnn_model import CNNTextClassifier
from lstm_model import LSTMTextClassifier
from bert_model import BERTTextClassifier

import matplotlib.pyplot as plt
import seaborn as sns


class MedicalTextClassification:
    """
    Main pipeline for medical text classification
    """
    
    def __init__(self, csv_path='archive/mtsamples.csv'):
        """
        Initialize pipeline
        
        Args:
            csv_path: Path to dataset
        """
        self.csv_path = csv_path
        self.data = None
        self.preprocessor = None
        self.ml_results = {}
        self.dl_results = {}
        self.all_results = {}
        
    def run_complete_pipeline(self, skip_bert=False, skip_visualizations=False):
        """
        Run the complete pipeline
        
        Args:
            skip_bert: Skip BERT training (takes long time)
            skip_visualizations: Skip visualization generation
        """
        print("="*70)
        print(" MEDICAL TEXT CLASSIFICATION - RESEARCH PAPER IMPLEMENTATION")
        print("="*70)
        
        # Step 1: Load and preprocess data
        print("\n" + "="*70)
        print("STEP 1: DATA LOADING AND PREPROCESSING")
        print("="*70)
        self.load_and_preprocess_data()
        
        # Step 2: Generate visualizations
        if not skip_visualizations:
            print("\n" + "="*70)
            print("STEP 2: GENERATING VISUALIZATIONS")
            print("="*70)
            self.generate_visualizations()
        
        # Step 3: Train ML classifiers
        print("\n" + "="*70)
        print("STEP 3: TRAINING MACHINE LEARNING CLASSIFIERS")
        print("="*70)
        self.train_ml_classifiers()
        
        # Step 4: Train CNN
        print("\n" + "="*70)
        print("STEP 4: TRAINING CNN MODEL")
        print("="*70)
        self.train_cnn_model()
        
        # Step 5: Train LSTM (Best performing model)
        print("\n" + "="*70)
        print("STEP 5: TRAINING LSTM MODEL (BEST PERFORMER)")
        print("="*70)
        self.train_lstm_model()
        
        # Step 6: Train BERT (optional - takes long time)
        if not skip_bert:
            print("\n" + "="*70)
            print("STEP 6: TRAINING BERT MODEL")
            print("="*70)
            self.train_bert_model()
        else:
            print("\n" + "="*70)
            print("STEP 6: SKIPPING BERT MODEL (use skip_bert=False to train)")
            print("="*70)
        
        # Step 7: Compare all results
        print("\n" + "="*70)
        print("STEP 7: COMPARING ALL MODELS")
        print("="*70)
        self.compare_all_models()
        
        # Step 8: Save results
        print("\n" + "="*70)
        print("STEP 8: SAVING RESULTS")
        print("="*70)
        self.save_results()
        
        print("\n" + "="*70)
        print(" PIPELINE COMPLETE!")
        print("="*70)
        
    def load_and_preprocess_data(self):
        """Load and preprocess data"""
        self.data = load_and_split_data(self.csv_path)
        self.preprocessor = self.data['preprocessor']
        
        print(f"\nData loaded successfully!")
        print(f"Training samples: {len(self.data['X_train'])}")
        print(f"Test samples: {len(self.data['X_test'])}")
        
    def generate_visualizations(self):
        """Generate all visualizations from the paper"""
        from visualizations import create_all_visualizations
        
        os.makedirs('results/visualizations', exist_ok=True)
        
        create_all_visualizations(
            self.data['df'],
            self.data['X_train'],
            self.data['y_train'],
            output_dir='results/visualizations'
        )
        
    def train_ml_classifiers(self):
        """Train all ML classifiers (SVM, DT, RF, NB, XGBoost)"""
        # Create TF-IDF features
        X_train_tfidf, X_test_tfidf = self.preprocessor.create_tfidf_features(
            self.data['X_train'],
            self.data['X_test']
        )
        
        # Train classifiers
        ml_pipeline = MLClassifierPipeline()
        self.ml_results = ml_pipeline.train_and_evaluate_all(
            X_train_tfidf,
            X_test_tfidf,
            self.data['y_train'],
            self.data['y_test']
        )
        
        # Save results table
        os.makedirs('results/metrics', exist_ok=True)
        results_table = ml_pipeline.create_results_table()
        results_table.to_csv('results/metrics/ml_classifiers_results.csv', index=False)
        print("\n" + "="*50)
        print("ML CLASSIFIERS RESULTS (Table 3 in paper)")
        print("="*50)
        print(results_table.to_string(index=False))
        
        # Plot comparison
        ml_pipeline.plot_comparison(save_path='results/visualizations/ml_comparison.png')
        
        # Plot ROC curves
        ml_pipeline.plot_roc_curves(
            X_test_tfidf,
            self.data['y_test'],
            save_dir='results/visualizations'
        )
        
        # Store for final comparison
        for name, metrics in self.ml_results.items():
            self.all_results[name] = metrics
            
        return ml_pipeline
    
    def train_cnn_model(self):
        """Train CNN model"""
        # Prepare sequences
        X_train_seq, X_test_seq, tokenizer = self.preprocessor.prepare_sequences_for_dl(
            self.data['X_train'],
            self.data['X_test'],
            sequence_length=500  # As per Table 4
        )
        
        # Split for validation
        X_train_cnn, X_val_cnn, y_train_cnn, y_val_cnn = train_test_split(
            X_train_seq,
            self.data['y_train'],
            test_size=0.1,
            random_state=42
        )
        
        # Initialize and build model
        cnn_classifier = CNNTextClassifier(
            vocab_size=10000,
            sequence_length=500,
            learning_rate=0.001
        )
        
        # Encode labels
        y_train_enc, y_test_enc = cnn_classifier.prepare_labels(
            self.data['y_train'],
            self.data['y_test']
        )
        y_train_cnn_enc = cnn_classifier.label_encoder.transform(y_train_cnn)
        y_val_cnn_enc = cnn_classifier.label_encoder.transform(y_val_cnn)
        
        # Rebuild with correct number of classes
        cnn_classifier.build_model()
        
        # Train
        cnn_classifier.train(
            X_train_cnn, y_train_cnn_enc,
            X_val_cnn, y_val_cnn_enc,
            epochs=10,
            batch_size=32
        )
        
        # Evaluate
        cnn_metrics = cnn_classifier.evaluate(X_test_seq, y_test_enc)
        
        # Plot training history
        cnn_classifier.plot_training_history(
            save_path='results/visualizations/cnn_training_history.png'
        )
        
        # Save model
        os.makedirs('models', exist_ok=True)
        cnn_classifier.save_model('models/cnn_model.h5')
        
        # Store results
        self.dl_results['CNN'] = cnn_metrics
        self.all_results['CNN'] = cnn_metrics
        
        return cnn_classifier
    
    def train_lstm_model(self):
        """Train LSTM model (Best performing model)"""
        # Prepare sequences with longer length for LSTM
        X_train_seq, X_test_seq, tokenizer = self.preprocessor.prepare_sequences_for_dl(
            self.data['X_train'],
            self.data['X_test'],
            sequence_length=1000  # As per Table 4
        )
        
        # Split for validation
        X_train_lstm, X_val_lstm, y_train_lstm, y_val_lstm = train_test_split(
            X_train_seq,
            self.data['y_train'],
            test_size=0.1,
            random_state=42
        )
        
        # Initialize and build model
        lstm_classifier = LSTMTextClassifier(
            vocab_size=10000,
            sequence_length=1000,
            learning_rate=0.001
        )
        
        # Encode labels
        y_train_enc, y_test_enc = lstm_classifier.prepare_labels(
            self.data['y_train'],
            self.data['y_test']
        )
        y_train_lstm_enc = lstm_classifier.label_encoder.transform(y_train_lstm)
        y_val_lstm_enc = lstm_classifier.label_encoder.transform(y_val_lstm)
        
        # Rebuild with correct number of classes
        lstm_classifier.build_model()
        
        # Train
        lstm_classifier.train(
            X_train_lstm, y_train_lstm_enc,
            X_val_lstm, y_val_lstm_enc,
            epochs=10,
            batch_size=32
        )
        
        # Evaluate
        lstm_metrics = lstm_classifier.evaluate(X_test_seq, y_test_enc)
        
        # Plot training history (Figure 12 in paper)
        lstm_classifier.plot_training_history(
            save_path='results/visualizations/lstm_training_history.png'
        )
        
        # Save model
        lstm_classifier.save_model('models/lstm_model.h5')
        
        # Store results
        self.dl_results['LSTM'] = lstm_metrics
        self.all_results['LSTM'] = lstm_metrics
        
        print("\n" + "="*50)
        print("LSTM is the BEST PERFORMING MODEL as per paper!")
        print("="*50)
        
        return lstm_classifier
    
    def train_bert_model(self):
        """Train BERT model (takes longer time)"""
        import torch
        
        # Check if CUDA available
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Training BERT on: {device}")
        
        if device.type == 'cpu':
            print("WARNING: Training BERT on CPU will be very slow!")
            print("Consider using a smaller subset or skip BERT training.")
        
        # Split for validation
        X_train_bert, X_val_bert, y_train_bert, y_val_bert = train_test_split(
            self.data['X_train'],
            self.data['y_train'],
            test_size=0.1,
            random_state=42
        )
        
        # Initialize BERT
        bert_classifier = BERTTextClassifier(
            max_length=512,
            learning_rate=5e-5
        )
        
        # Encode labels
        y_train_enc, y_test_enc = bert_classifier.prepare_labels(
            self.data['y_train'],
            self.data['y_test']
        )
        y_train_bert_enc = bert_classifier.label_encoder.transform(y_train_bert)
        y_val_bert_enc = bert_classifier.label_encoder.transform(y_val_bert)
        
        # Build model
        bert_classifier.build_model()
        
        # Train (smaller epochs for demo, use 10 for full training)
        bert_classifier.train(
            X_train_bert, y_train_bert_enc,
            X_val_bert, y_val_bert_enc,
            epochs=3,  # Reduced for faster execution
            batch_size=16  # Reduced batch size to fit in memory
        )
        
        # Evaluate
        bert_metrics = bert_classifier.evaluate(
            self.data['X_test'],
            y_test_enc,
            batch_size=16
        )
        
        # Plot training history (Figure 14 in paper)
        bert_classifier.plot_training_history(
            save_path='results/visualizations/bert_training_history.png'
        )
        
        # Save model
        bert_classifier.save_model('models/bert_model')
        
        # Store results
        self.dl_results['BERT'] = bert_metrics
        self.all_results['BERT'] = bert_metrics
        
        return bert_classifier
    
    def compare_all_models(self):
        """Compare all models and create final results table"""
        # Create comparison table
        comparison_data = {
            'Model': [],
            'Precision': [],
            'Recall': [],
            'F1-score': [],
            'Accuracy': []
        }
        
        for model_name in ['SVM', 'Decision Tree', 'Random Forest', 'Naive Bayes', 
                           'XGBoost', 'CNN', 'LSTM', 'BERT']:
            if model_name in self.all_results:
                metrics = self.all_results[model_name]
                comparison_data['Model'].append(model_name)
                comparison_data['Precision'].append(f"{metrics['Precision']:.3f}")
                comparison_data['Recall'].append(f"{metrics['Recall']:.3f}")
                comparison_data['F1-score'].append(f"{metrics['F1-score']:.3f}")
                comparison_data['Accuracy'].append(f"{metrics['Accuracy']:.3f}")
        
        comparison_df = pd.DataFrame(comparison_data)
        
        print("\n" + "="*70)
        print("FINAL RESULTS - ALL MODELS COMPARISON")
        print("="*70)
        print(comparison_df.to_string(index=False))
        
        # Save to file
        comparison_df.to_csv('results/metrics/all_models_comparison.csv', index=False)
        
        # Plot comparison (Figure 13 in paper)
        self.plot_final_comparison(comparison_df)
        
        return comparison_df
    
    def plot_final_comparison(self, comparison_df):
        """Plot comparison of all models (Figure 13)"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        metrics = ['Precision', 'Recall', 'F1-score', 'Accuracy']
        colors = plt.cm.tab20(np.linspace(0, 1, len(comparison_df)))
        
        for idx, metric in enumerate(metrics):
            values = comparison_df[metric].astype(float)
            models = comparison_df['Model']
            
            bars = axes[idx].barh(models, values, color=colors)
            axes[idx].set_xlabel(metric, fontsize=12, fontweight='bold')
            axes[idx].set_title(f'{metric} Comparison', fontsize=14, fontweight='bold')
            axes[idx].set_xlim([0, 1])
            axes[idx].grid(axis='x', alpha=0.3)
            
            # Highlight best model
            best_idx = values.argmax()
            bars[best_idx].set_color('gold')
            bars[best_idx].set_edgecolor('black')
            bars[best_idx].set_linewidth(2)
            
            # Add value labels
            for i, v in enumerate(values):
                axes[idx].text(v + 0.02, i, f'{v:.3f}', 
                              va='center', fontsize=9,
                              fontweight='bold' if i == best_idx else 'normal')
        
        plt.suptitle('Medical Text Classification - Model Comparison\n(LSTM Expected to Perform Best)', 
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        plt.savefig('results/visualizations/final_model_comparison.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"\nFinal comparison plot saved to: results/visualizations/final_model_comparison.png")
    
    def save_results(self):
        """Save all results and summaries"""
        # Save summary
        with open('results/summary.txt', 'w') as f:
            f.write("="*70 + "\n")
            f.write(" MEDICAL TEXT CLASSIFICATION - RESULTS SUMMARY\n")
            f.write("="*70 + "\n\n")
            
            f.write("Research Paper Implementation:\n")
            f.write("NLP-based clinical text classification and sentiment analyses\n")
            f.write("of complex medical transcripts using transformer model and ML classifiers\n")
            f.write("by Pratiyush Guleria (2024)\n\n")
            
            f.write("Dataset: MTSamples medical transcription dataset\n")
            f.write(f"Total samples: {len(self.data['df'])}\n")
            f.write(f"Training samples: {len(self.data['X_train'])}\n")
            f.write(f"Test samples: {len(self.data['X_test'])}\n")
            f.write(f"Number of classes: {self.data['y_train'].nunique()}\n\n")
            
            f.write("="*70 + "\n")
            f.write(" RESULTS\n")
            f.write("="*70 + "\n\n")
            
            for model_name, metrics in sorted(self.all_results.items(), 
                                             key=lambda x: x[1]['Accuracy'], 
                                             reverse=True):
                f.write(f"{model_name}:\n")
                f.write(f"  Accuracy:  {metrics['Accuracy']:.3f}\n")
                f.write(f"  Precision: {metrics['Precision']:.3f}\n")
                f.write(f"  Recall:    {metrics['Recall']:.3f}\n")
                f.write(f"  F1-score:  {metrics['F1-score']:.3f}\n\n")
            
            f.write("="*70 + "\n")
            f.write(" EXPECTED RESULTS FROM PAPER\n")
            f.write("="*70 + "\n\n")
            f.write("LSTM (Best Model):\n")
            f.write("  Accuracy:  0.940\n")
            f.write("  Precision: 0.870\n")
            f.write("  Recall:    0.930\n")
            f.write("  F1-score:  0.900\n\n")
            
        print("\nResults summary saved to: results/summary.txt")
        print("\nAll visualizations saved to: results/visualizations/")
        print("All metrics saved to: results/metrics/")
        print("All models saved to: models/")


if __name__ == "__main__":
    # Run complete pipeline
    pipeline = MedicalTextClassification()
    
    # Run pipeline (skip BERT by default to save time, set skip_bert=False to train BERT)
    pipeline.run_complete_pipeline(
        skip_bert=True,  # Set to False to train BERT (takes long time)
        skip_visualizations=False
    )
