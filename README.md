# Medical Text Classification - Research Paper Implementation

## Overview

This project implements the methodology from the research paper:
**"NLP-based clinical text classification and sentiment analyses of complex medical transcripts using transformer model and machine learning classifiers"** by Pratiyush Guleria (2024)

Published in: Neural Computing and Applications (2025) 37:341–366

## Dataset

- **Name**: MTSamples Medical Transcription Dataset
- **Size**: 4,999 medical transcription samples
- **Columns**: 6 (description, medical_specialty, sample_name, transcription, keywords)
- **Task**: Multi-class classification of medical specialties from transcription text
- **Classes**: 40 different medical specialties

## Models Implemented

### Machine Learning Classifiers
1. **Support Vector Machine (SVM)** - Section 2.2.1
2. **Decision Tree (DT)** - Section 2.2.2
3. **Random Forest (RF)** - Section 2.2.3
4. **Naive Bayes (NB)** - Section 2.2.4
5. **XGBoost** - Section 2.2.5

### Deep Learning Models
1. **CNN (Convolutional Neural Network)** - Section 2.3, Figure 3
   - Embedding + Conv1D layers + MaxPooling + Dense
   - Sequence length: 500
   
2. **LSTM (Long Short-Term Memory)** - Section 2.5, Figure 5
   - Best performing model in the paper
   - Sequence length: 1000
   - **Expected**: 94% accuracy, 87% precision, 93% recall, 90% F1-score
   
3. **BERT (Bidirectional Encoder Representations from Transformers)** - Section 2.4, Figure 4
   - Pre-trained bert-base-uncased with fine-tuning
   - Sequence length: 512

## Expected Results (from Paper)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **LSTM** (Best) | **0.94** | **0.87** | **0.93** | **0.90** |
| BERT | 0.68 | 0.70 | 0.68 | 0.67 |
| CNN | 0.66 | 0.68 | 0.65 | 0.65 |
| SVM | 0.65 | 0.68 | 0.65 | 0.64 |
| Decision Tree | 0.60 | 0.75 | 0.60 | 0.67 |
| Random Forest | 0.60 | 0.66 | 0.57 | 0.60 |
| Naive Bayes | 0.61 | 0.70 | 0.61 | 0.64 |
| XGBoost | 0.61 | 0.67 | 0.59 | 0.61 |

## Project Structure

```
Project/
├── archive/
│   └── mtsamples.csv          # Dataset
├── src/
│   ├── data_preprocessing.py   # Data loading and preprocessing
│   ├── visualizations.py       # Visualization generation (Figures 6-11)
│   ├── ml_classifiers.py       # ML classifiers (SVM, DT, RF, NB, XGBoost)
│   ├── cnn_model.py           # CNN model
│   ├── lstm_model.py          # LSTM model (best performer)
│   └── bert_model.py          # BERT transformer model
├── results/
│   ├── visualizations/        # All generated plots and figures
│   ├── metrics/               # Performance metrics
│   └── summary.txt            # Results summary
├── models/                    # Saved trained models
├── notebooks/                 # Jupyter notebooks for exploration
├── main.py                   # Main execution script
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## Installation

### Prerequisites
- Python 3.8+
- pip

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Additional NLTK Data
The script will automatically download required NLTK data (punkt, stopwords, wordnet) on first run.

## Usage

### Quick Start - Run Complete Pipeline

```bash
python main.py
```

This will:
1. Load and preprocess the MTSamples dataset
2. Generate all visualizations (word clouds, distributions, sentiment analysis)
3. Train all ML classifiers (SVM, DT, RF, NB, XGBoost)
4. Train CNN model
5. Train LSTM model (best performer)
6. Skip BERT training by default (set `skip_bert=False` to train)
7. Compare all models and generate results

### Training Individual Models

```python
from src.data_preprocessing import load_and_split_data
from src.lstm_model import LSTMTextClassifier

# Load data
data = load_and_split_data('archive/mtsamples.csv')

# Train LSTM
lstm = LSTMTextClassifier(vocab_size=10000, sequence_length=1000)
lstm.build_model()
# ... prepare sequences and train
```

### Hyperparameters (from Table 4 in Paper)

#### LSTM (Best Model)
- Optimizer: Adam
- Learning rate: 0.001
- Epochs: 10
- Batch size: 32
- Sequence length: 1000
- Activation: Tanh
- Vocabulary size: 10,000

#### CNN
- Optimizer: Adam
- Learning rate: 0.001
- Epochs: 10
- Batch size: 32
- Sequence length: 500
- Activation: ReLU
- Vocabulary size: 10,000

#### BERT
- Model: bert-base-uncased
- Optimizer: AdamW
- Learning rate: 5e-5
- Epochs: 10
- Batch size: 32
- Sequence length: 512
- Activation: GELU
- Vocabulary size: 10,000

## Generated Outputs

### Visualizations
- **Word Clouds**: Top frequent medical terms
- **Top Words Bar Charts**: Most common words per attribute (Figure 6)
- **Frequency Distributions**: Word frequency plots (Figure 7)
- **Sentence Length Distribution**: Distribution of text lengths (Figure 8)
- **Medical Specialty Distribution**: Class distribution (Figure 9)
- **Sentiment Analysis**: Compound sentiment scores (Figures 10-11)
- **Training History**: Loss and accuracy curves (Figures 12, 14, 15)
- **Model Comparison**: Bar charts comparing all models (Figure 13)
- **ROC Curves**: For each classifier (Figure 16)

### Metrics Files
- `results/metrics/ml_classifiers_results.csv`: ML classifier results
- `results/metrics/all_models_comparison.csv`: Complete comparison table
- `results/summary.txt`: Detailed summary of all results

### Trained Models
- `models/cnn_model.h5`: Trained CNN model
- `models/lstm_model.h5`: Trained LSTM model
- `models/bert_model/`: Trained BERT model directory

## Key Implementation Details

### Text Preprocessing Pipeline
1. Lowercase conversion
2. Punctuation removal
3. Tokenization (NLTK)
4. Stopword removal
5. Lemmatization
6. TF-IDF vectorization for ML models
7. Sequence padding for DL models

### Evaluation Metrics
- **Accuracy** (Equation 25): Overall correctness
- **Precision** (Equation 24): True positive rate
- **Recall** (Equation 26): Sensitivity
- **F1-Score** (Equation 27): Harmonic mean of precision and recall

## Performance Notes

- **LSTM** is expected to achieve the best performance (~94% accuracy)
- **BERT** training is computationally intensive (skipped by default)
- GPU recommended for BERT training
- Full pipeline execution: ~30-60 minutes (without BERT), ~2-4 hours (with BERT)

## Research Paper Reference

```bibtex
@article{guleria2024nlp,
  title={NLP-based clinical text classification and sentiment analyses of complex medical transcripts using transformer model and machine learning classifiers},
  author={Guleria, Pratiyush},
  journal={Neural Computing and Applications},
  volume={37},
  pages={341--366},
  year={2025},
  publisher={Springer}
}
```

## Dataset Source

MTSamples Medical Transcription Dataset:
https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions

## Methodology Summary

The implementation follows the exact methodology from the paper:
1. **Data Preprocessing** (Section 2.1): Text cleaning, tokenization, lemmatization
2. **ML Classifiers** (Section 2.2): SVM, DT, RF, NB, XGBoost with TF-IDF features
3. **CNN** (Section 2.3): Convolutional layers for sequential text processing
4. **LSTM** (Section 2.5): Gated recurrent units with memory cells - **Best Model**
5. **BERT** (Section 2.4): Fine-tuned transformer with bidirectional attention
6. **Evaluation** (Section 3): Comprehensive metrics and visualizations

## License

This is an educational implementation of the research paper methodology for academic purposes.

## Author

Implementation by: Project Team
Based on research by: Pratiyush Guleria (NIELIT Shimla, India)

## Contact

For questions or issues regarding this implementation, please refer to the research paper or create an issue in the project repository.

---

**Note**: Actual results may vary slightly from the paper due to randomization in train/test splits and model initialization. The LSTM model should consistently outperform other models with accuracy around 90-94%.
