# Plagiarism Detector and Analyzer using AI/ML

This mini-project implements a plagiarism detector using Sentence-BERT embeddings and a logistic regression classifier.

## Features
- Creates a sample repository of documents
- Generates a plagiarized query file
- Computes sentence embeddings with `sentence-transformers`
- Extracts features: cosine similarity, length difference, word overlap
- Trains a logistic regression model
- Outputs a plagiarism report

## Requirements
- Python 3.14+
- `numpy`
- `scikit-learn`
- `sentence-transformers`

## Install dependencies
```powershell
C:\Python314\python.exe -m pip install -r requirements.txt
```

## Run the project
```powershell
C:\Python314\python.exe plagiarism_detector.py
```

## Optional arguments
```powershell
C:\Python314\python.exe plagiarism_detector.py --threshold 0.75 --model-name all-MiniLM-L6-v2
```

The script will create sample repository documents and a sample plagiarized query file in `data/` if they do not already exist.
