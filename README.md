# TIES4200 - Natural Language Processing Course Work

This repository contains all coursework for TIES4200, including individual assignments and the main project focused on Finnish language NLP tasks.

## Repository Structure

```
TIES4200/
├── Assignment Tasks/          # Individual assignments
│   ├── language_classification_model.py
│   ├── sentiment_analysis.py
│   ├── spell_checker.py
│   ├── finnish_dictionary.xml
│   └── requirements.txt
├── dataset/                   # Data handling utilities
│   ├── data_loader.py
│   ├── finchat_chat_conversations.csv
│   └── joukahainen.xml.gz
├── main_project/              # Main project
│   └── puhukieli_kirjakieli_classification.ipynb
├── self_review.md             # Self review document
└── README.md
```

## Individual Assignments

### 1. Spell Checker (`spell_checker.py`)
Finnish spell checker using edit distance algorithm.
- **Dataset:** Finnish dictionary (XML format with word forms)
- **Methods:** Minimum edit distance (Levenshtein distance), dynamic programming
- **Concepts:** String similarity, edit operations (insert, delete, substitute)

### 2. Language Classification (`language_classification_model.py`)
Multi-language text classification using traditional ML approaches.
- **Dataset:** ScandSent (Swedish, Norwegian, English, Finnish, Danish)
- **Methods:** TF-IDF vectorization, Logistic Regression
- **Concepts:** N-gram feature extraction, text encoding, multi-class classification

### 3. Sentiment Analysis (`sentiment_analysis.py`)
Fine-tuning a pre-trained transformer model for Finnish sentiment classification.
- **Dataset:** ScandSent (filtered to Finnish)
- **Model:** `nlptown/bert-base-multilingual-uncased-sentiment`
- **Methods:** Hugging Face Trainer API, early stopping, evaluation metrics
- **Concepts:** Transfer learning, tokenization, transformer fine-tuning

## Main Project

### Finnish Spoken vs Written Text Classification (`puhukieli_kirjakieli_classification.ipynb`)

Binary classification task to distinguish between spoken Finnish (puhekieli) and written Finnish (kirjakieli).

**Datasets:**
- Written Finnish: Turku Paraphrase Corpus (83,645 samples)
- Spoken Finnish: FinChat chat conversations (3,628 samples)

**Approach:**
- Transfer learning with frozen BERT base layers
- Custom classification head with dropout
- Class weighting to handle data imbalance (23:1 ratio)
- Evaluation using F1-score, precision, recall, and confusion matrix

**Key Design Choices:**
- Froze pre-trained layers to prevent overfitting on limited spoken data
- Applied class weights to address significant class imbalance
- Used dropout (0.3) for regularization

## Setup and Running

### Prerequisites
- Python 3.9+
- Virtual environment recommended

### Installation
```bash
cd TIES4200
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install torch transformers accelerate datasets scikit-learn pandas numpy matplotlib jupyter
```

### Running Assignments
```bash
# Language Classification
python "Assignment Tasks/language_classification_model.py"

# Sentiment Analysis
python "Assignment Tasks/sentiment_analysis.py"

# Spell Checker
python "Assignment Tasks/spell_checker.py"
```

### Running Main Project
```bash
jupyter notebook "main_project/puhukieli_kirjakieli_classification.ipynb"
```

## Course Learning Outcomes

This coursework demonstrates understanding of:
- Text preprocessing and tokenization
- N-grams and language modeling fundamentals
- Edit distance algorithms for string matching
- Word embeddings and vector representations
- Transformer architecture and attention mechanisms
- Transfer learning and fine-tuning strategies
- Handling imbalanced datasets in NLP

## Data Sources

- [ScandSent Dataset](https://huggingface.co/datasets/timpal0l/scandisent) - Scandinavian sentiment data
- [Turku Paraphrase Corpus](https://huggingface.co/datasets/GEM/turku_paraphrase_corpus) - Finnish written text
- [FinChat Corpus](https://clarino.uib.no/comedi/editor/lb-2022060801) - Finnish chat conversations via [Kielipankki](https://www.kielipankki.fi/corpora/)
- [Finnish Dictionary](https://voikko.puimula.org/) - Voikko/Joukahainen vocabulary database

## Author

Iheme Tobechukwu Progress
