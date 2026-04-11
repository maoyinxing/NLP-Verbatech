# Movie Review Sentiment Analysis

This project investigates **movie review sentiment analysis** using both traditional and transformer-based NLP methods. The main goal is to classify English movie reviews as **positive** or **negative**, compare multiple modelling approaches, and present the final system through an interactive **Gradio** demo.

## Project Overview

Movie reviews often express clear opinions, but many also contain subtle, mixed, or near-neutral sentiment. To keep the task well-defined and manageable, this project formulates sentiment analysis as a **binary classification problem**. Wherever possible, we focus on clearly positive and clearly negative reviews, while ambiguous or weakly opinionated cases are discussed in the qualitative analysis.

Our project includes:

- a **rule-based baseline** using **VADER**
- comparison with **existing pre-trained / fine-tuned sentiment models**
- **fine-tuning a transformer model** on movie review data
- **quantitative and qualitative evaluation**
- an interactive **Gradio interface** for real-time testing

## Problem Definition

- **Task:** Sentiment Analysis
- **Domain:** Movie Reviews / Film Criticism
- **Input:** Raw English movie review text
- **Output:** Sentiment label (`positive` or `negative`)

## Datasets

We use two publicly available movie review datasets:

- **IMDb Movie Reviews**
- **Rotten Tomatoes Movie Review dataset**

These datasets are processed into a unified format so that all models can be trained and evaluated consistently.

### Label Strategy

We use a **binary sentiment setup**:

- `positive = 1`
- `negative = 0`

This is a deliberate design choice for three reasons:

1. Binary sentiment classification is the most common and stable setup for movie review benchmarks.
2. It allows cleaner comparison across baseline, pre-trained, and fine-tuned models.
3. Some movie reviews are ambiguous, weakly opinionated, or mixed in sentiment. Instead of forcing a full three-class formulation, these cases are handled through data filtering where possible and discussed in the error analysis.

If a dataset includes ratings or borderline examples, ambiguous near-neutral instances may be removed during preprocessing to reduce label noise.

## Lexicon Resource

We use **VADER (Valence Aware Dictionary and Sentiment Reasoner)** as the sentiment lexicon for the rule-based baseline.

## Methods

### 1. Rule-Based Baseline
We implement a simple baseline using **VADER** from `nltk.sentiment`.
Each review is assigned a sentiment score, which is then mapped to a binary label.

This baseline is intentionally simple and serves as a reference point for more advanced approaches.

### 2. Existing Pre-trained / Fine-tuned Models
We compare the baseline with multiple existing sentiment models, such as:

- **BERT-based sentiment model**
- **LLaMA or another transformer-based sentiment model** (depending on availability and feasibility)

These models provide a strong off-the-shelf benchmark.

### 3. Fine-Tuned Transformer Model
We fine-tune a transformer model such as:

- **DistilBERT**, or
- **BERT**

on one of the movie review datasets, and compare its performance with the baseline and the existing pre-trained models.

## Evaluation

We evaluate the system in multiple ways.

### Quantitative Evaluation
We report standard classification metrics:

- Accuracy
- Precision
- Recall
- F1-score

We may also include a confusion matrix for clearer comparison.

### Qualitative Evaluation
We analyse misclassified examples and group them into common error types, such as:

- sarcasm or irony
- mixed sentiment in the same review
- implicit sentiment
- long reviews with conflicting cues
- negation patterns such as “not bad”

This part is important because it shows the limitations of binary sentiment classification and highlights cases that are difficult for both lexicon-based and transformer-based models.

## Gradio Demo

The final system is presented through a **Gradio** web interface.

Users can enter raw English movie reviews in real time, and the system will return:

- the predicted sentiment label
- optionally, a confidence score or probability
- potentially, outputs from multiple models for comparison

This makes the project easy to demonstrate and interact with during presentation.

## Repository Structure

A possible repository structure is shown below:

```text
.
├── data/
│   ├── raw/
│   ├── processed/
├── notebooks/
├── src/
│   ├── data_preprocessing.py
│   ├── vader_baseline.py
│   ├── pretrained_models.py
│   ├── finetune_transformer.py
│   ├── evaluate.py
│   ├── app.py
├── results/
│   ├── figures/
│   ├── tables/
├── requirements.txt
├── README.md
```

## Planned Workflow

1. Download and inspect the IMDb and Rotten Tomatoes datasets.
2. Clean and standardise the text and labels.
3. Build the **VADER baseline**.
4. Run one or more **existing sentiment models**.
5. Fine-tune a **transformer model** on the training data.
6. Evaluate all models using the same metrics.
7. Perform qualitative error analysis.
8. Deploy the final demo with **Gradio**.

## Main Deliverables

This project is designed to satisfy the following course components:

- **Codebase:** runnable, commented, and understandable
- **Report:** explains problem, datasets, methods, results, and analysis
- **Presentation:** presents the technical approach and findings
- **Demo:** interactive sentiment prediction using Gradio

## Notes on Scope

This project does **not** attempt to fully model neutral sentiment as a separate class in the main task. Instead, it prioritises a cleaner and more reliable binary formulation. Reviews with ambiguous or near-neutral sentiment are acknowledged as an important limitation and will be discussed in the qualitative analysis.

## Team Goal

Our goal is to build a sentiment analysis system that is:

- technically sound
- easy to compare across methods
- interpretable through error analysis
- simple to demonstrate interactively

## Future Extensions

Possible future improvements include:

- adding a **neutral** class
- handling **mixed sentiment** more explicitly
- using **ordinal sentiment prediction**
- improving explainability through attention visualisation or feature analysis
- testing cross-dataset generalisation

## License

This repository is created for academic coursework in **COMP6713**.
