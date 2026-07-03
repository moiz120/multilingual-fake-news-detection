# Multilingual Fake News Detection

A fake news classification system trained on English, Urdu, and Roman Urdu news text, combining classical ML and deep learning approaches with adversarial robustness testing.

## Overview

This project builds and compares multiple models to classify news articles as **Fake** or **Real** across three languages/scripts — English, Urdu, and Roman Urdu — and evaluates how well the models hold up against adversarial text attacks (synonym substitution).

## Pipeline

**1. Data Collection**
- Combined multiple sources: English fake/real news dataset, Urdu news data, Roman Urdu data
- Balanced dataset sizes across languages for fair training

**2. Preprocessing**
- Custom stopword handling for English and Roman Urdu
- Text cleaning and normalization pipeline

**3. Embeddings**
- Custom-trained Word2Vec embeddings on the combined corpus
- Character-level embeddings (covering both Latin and Urdu script characters)
- Hybrid word + character representation

**4. Classical ML Model**
- TF-IDF features combined with embedding features
- SVM (RBF kernel) classifier with feature scaling

**5. Deep Learning Model**
- Bidirectional GRU with Conv1D and attention-style pooling layers
- Trained with early stopping on validation loss

**6. Adversarial Robustness Testing**
- Synonym-replacement attacks on correctly classified samples
- Analysis of failed predictions post-attack to evaluate model robustness

**7. Model Persistence**
- Saved trained models (SVM, TF-IDF vectorizer, scaler, GRU) for inference/demo use

## Tech Stack

- Python, Pandas, NumPy
- NLTK (stopword removal)
- Scikit-learn (SVM, TF-IDF, evaluation metrics)
- TensorFlow / Keras (GRU model)
- Matplotlib, Seaborn (visualization)

## Running the Notebook

Built and run in Google Colab.

1. Open the notebook in Colab
2. Run cells sequentially — data collection cells fetch datasets directly from public sources
3. Preprocessing, embedding training, model training, and evaluation follow in order
4. Final cells save trained models and provide a prediction function for live testing

## Notes

This project explores robustness in multilingual NLP — comparing how a classical ML pipeline (SVM + TF-IDF) and a deep learning pipeline (GRU with hybrid embeddings) perform on fake news detection, and how vulnerable each is to simple adversarial text perturbations.
