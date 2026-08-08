# CIPHER — Aggressive Message Detection Prototype

CIPHER is an NLP prototype for identifying **aggressive/toxic language in messages** using classical machine-learning text representations and linear classifiers.

> The current public repository contains the analysis/modeling component rather than a complete messaging application.

## Objective

Given a message:

```text
raw text
   ↓
TF-IDF representation
   ↓
classifier
   ↓
aggressive / normal
```

The goal is to detect potentially aggressive messages while keeping the model lightweight enough for practical integration into a messaging workflow.

## Text Representation

The notebook uses `TfidfVectorizer` with:

- lowercase text
- unigrams and bigrams
- `min_df=5`
- `max_df=0.9`

This converts text into sparse numerical features.

## Models

The notebook compares:

- Logistic Regression
- Linear Support Vector Classifier

Model selection focuses particularly on identifying the aggressive class effectively.

## Recorded Evaluation

Both linear models record approximately **96% overall accuracy** on the notebook's held-out set.

For the aggressive/positive class, the recorded metrics are approximately:

### Logistic Regression

- Precision: **0.77**
- Recall: **0.80**
- F1-score: **0.79**

### Linear SVC

- Precision: **0.79**
- Recall: **0.79**
- F1-score: **0.79**

The notebook chooses **Logistic Regression** because of its slightly higher recall for the target aggressive class.

## Decision Threshold

The interactive `chat()` logic uses a probability threshold around:

```text
0.75
```

to flag a message as aggressive.

This illustrates an important concept: deployment behavior depends not only on the model, but also on the selected classification threshold.

## Saved Artifacts

The repository includes serialized artifacts such as:

- `final_model.joblib`
- `tfidf_vectorizer.joblib`

These can be loaded for inference without retraining.

## Tech Stack

- Python
- Jupyter Notebook
- scikit-learn
- TF-IDF
- Logistic Regression
- LinearSVC
- Joblib
- Pandas / NumPy

## Limitations

- This is not a production moderation system.
- Toxicity/aggression labels can be subjective.
- Overall accuracy can hide minority-class errors.
- Real chat language may differ significantly from the training distribution.
- False positives can be harmful in a communication product.

## Future Improvements

- Add ROC and precision-recall curves.
- Calibrate output probabilities.
- Tune threshold based on target precision/recall.
- Add out-of-domain evaluation.
- Compare with transformer embeddings.
- Add multilingual testing.
- Add explainability via influential n-grams.
- Build a small front-end/API demo.

## Responsible-Use Note

The model should assist moderation or user-awareness workflows, not be treated as an infallible judge of intent.

## Author

**Divyadarshee Dash**
