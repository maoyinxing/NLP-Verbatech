# NLP-Verbatech

Movie review sentiment analysis using a rule-based baseline and LLaMA-based methods. This repository currently contains:

- a shared preprocessing pipeline for IMDb and Rotten Tomatoes reviews
- a VADER rule-based baseline
- LLaMA 3.2-3B experiments for zero-shot, few-shot, Prefix Tuning, and LoRA fine-tuning
- saved PEFT adapters and prediction outputs
- an evaluation notebook with comparison plots
- a lightweight Gradio demo

The repository is organised as a coursework-style experiment workspace rather than a polished Python package. Some scripts are fully runnable as-is, while others assume access to local data files, Hugging Face model permissions, and a CUDA-capable environment.

## Project Scope

The task is binary sentiment classification for English movie reviews:

- `1` = positive
- `0` = negative

The project combines two datasets into a unified format and compares multiple approaches with increasing model complexity:

- VADER baseline
- LLaMA zero-shot prompting
- LLaMA few-shot prompting
- Prefix-Tuned LLaMA
- LoRA-Tuned LLaMA with a separate classification head

## Repository Layout

```text
NLP-Verbatech/
├── baseline/
│   └── vader_baseline.ipynb
├── dataset/
│   ├── dataset_processing.ipynb
│   └── processed/
│       ├── imdb_*.csv
│       ├── rt_*.csv
│       └── merged_*.csv
├── evaluation/
│   └── llama_evaluation.ipynb
├── models/
│   ├── LLaMA.py
│   ├── Prefix_LLaMA.py
│   └── LoRA_LLaMA.py
├── prefix_adapter/
├── lora_adapter/
├── results/
│   ├── baseline/
│   ├── LLaMA/
│   ├── Prefix_LLaMA/
│   ├── LoRA_LLaMA/
│   └── evaluation/
├── baseline.md
├── gradio_demo.py
├── requirements-baseline.txt
└── README.md
```

## Datasets

Two public movie-review datasets are used:

- IMDb Movie Reviews
- Rotten Tomatoes Movie Review dataset

The preprocessing notebook standardises both datasets into a shared `text` / `label` format, applies light cleaning, and exports train, validation, and test CSV files under `dataset/processed/`.

Current processed split sizes in this repository are:

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| IMDb | 40,000 | 5,000 | 5,000 |
| Rotten Tomatoes | 8,530 | 1,066 | 1,066 |
| Merged | 48,530 | 6,066 | 6,066 |

All processed splits are balanced across positive and negative labels.

## Implemented Components

### 1. Dataset preprocessing

`dataset/dataset_processing.ipynb`:

- loads IMDb from raw local text files
- loads Rotten Tomatoes through the `datasets` library
- standardises both datasets into the same schema
- applies light text cleaning
- exports cleaned split files
- creates merged train, validation, and test sets

### 2. VADER baseline

`baseline/vader_baseline.ipynb` is the rule-based baseline for the project.

It:

- loads `dataset/processed/merged_test_clean.csv`
- computes VADER `compound` scores
- maps scores to binary labels with threshold `0.05`
- reports accuracy, precision, recall, and F1
- exports metrics, per-sample predictions, and threshold-sensitivity results

Related files:

- `baseline.md`
- `results/baseline/vader_metrics.csv`
- `results/baseline/vader_predictions.csv`
- `results/baseline/vader_threshold_sensitivity.csv`

### 3. Prompt-based LLaMA inference

`models/LLaMA.py` implements:

- zero-shot inference with `meta-llama/Llama-3.2-3B-Instruct`
- few-shot inference using labelled examples inserted into the chat prompt

The script saves prediction outputs to `LLaMA_predictions.xlsx` when run. A committed copy of results is stored under `results/LLaMA/`.

### 4. Prefix Tuning

`models/Prefix_LLaMA.py` fine-tunes the same LLaMA backbone with PEFT Prefix Tuning.

It:

- defines a prefix-tuning configuration
- trains on labelled data
- evaluates checkpoints on validation accuracy
- saves the selected adapter into `prefix_adapter/`
- exports test predictions to `Prefix_LLaMA_predictions.xlsx`

The committed prediction output is stored under `results/Prefix_LLaMA/`.

### 5. LoRA fine-tuning

`models/LoRA_LLaMA.py` applies LoRA to the LLaMA backbone and adds a separate two-class linear classification head.

It:

- wraps attention projection layers with LoRA
- adds a custom classifier on top of the final hidden state
- trains the classifier with cross-entropy loss
- saves the LoRA adapter to `lora_adapter/`
- saves the classifier head separately as `lora_adapter/classifier.pt`
- exports test predictions to `LoRA_LLaMA_predictions.xlsx`

The committed prediction output is stored under `results/LoRA_LLaMA/`.

## Saved Adapters

This repository already includes two PEFT adapter directories:

- `prefix_adapter/`
- `lora_adapter/`

These directories do not contain the full LLaMA base model. They contain the lightweight fine-tuned adapter weights and tokenizer files needed to reconstruct the tuned model together with the original base checkpoint.

For LoRA, note that the classification head is stored separately in:

- `lora_adapter/classifier.pt`

## Evaluation Artifacts

`evaluation/llama_evaluation.ipynb` compares the following models on a small balanced test set of 1,500 samples:

- VADER baseline
- LLaMA zero-shot
- LLaMA few-shot
- LoRA-LLaMA fine-tuned

The notebook generates:

- comparison tables
- confusion matrices
- agreement analysis
- error-analysis CSV output
- bar and radar plots

Generated artifacts are stored in `results/evaluation/`.

Current comparison metrics from `results/evaluation/llama_comparison_metrics.csv`:

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| VADER (Baseline) | 0.6887 | 0.6460 | 0.8347 | 0.7283 |
| LLaMA Zero-shot | 0.8727 | 0.9682 | 0.7707 | 0.8582 |
| LLaMA Few-shot | 0.9267 | 0.9278 | 0.9253 | 0.9266 |
| LoRA-LLaMA (Fine-tuned) | 0.9473 | 0.9420 | 0.9533 | 0.9476 |

Note:

- this evaluation notebook currently focuses on VADER, zero-shot, few-shot, and LoRA
- `Prefix_LLaMA` prediction outputs exist, but they are not included in the current comparison notebook
- the VADER baseline notebook in `baseline/` also reports a separate full-test result on `merged_test_clean.csv`

## Demo

`gradio_demo.py` provides a simple interface with four displayed model outputs:

- VADER
- LLaMA Zero-shot
- LLaMA Prefix
- LoRA-LLaMA

Important:

- the VADER part is real
- the three LLaMA outputs in the current demo are mock keyword-based functions
- the demo does not currently load `prefix_adapter/` or `lora_adapter/`

So the demo is useful as a UI prototype, but it is not yet a deployment script for the trained LLaMA models.

## How to Run

### Baseline only

Install the minimal baseline dependencies:

```bash
uv pip install -r requirements-baseline.txt
```

Then run the notebook:

- `baseline/vader_baseline.ipynb`

### Dataset preprocessing

Run:

- `dataset/dataset_processing.ipynb`

Requirements:

- local IMDb raw dataset available at the path expected by the notebook
- internet access for the Rotten Tomatoes Hugging Face dataset

### LLaMA experiments

Run the scripts in `models/` if you want to reproduce the LLaMA results.

Requirements:

- access to `meta-llama/Llama-3.2-3B-Instruct`
- a Hugging Face login token
- CUDA-capable hardware
- Python packages such as `torch`, `transformers`, `datasets`, `peft`, `trl`, `pandas`, `scikit-learn`, `openpyxl`, and `tqdm`

Important reproducibility note:

- the LLaMA scripts currently reference local files such as `../data/small_train_clean.csv`
- those `small_*` CSV files are not part of the committed `dataset/processed/` directory
- if you want to rerun the scripts, you may need to adjust input and output paths to match your local environment

### Evaluation notebook

Run:

- `evaluation/llama_evaluation.ipynb`

This notebook expects prediction files generated by the LLaMA experiment scripts. Depending on where those outputs are stored locally, you may need to adjust file paths before running the notebook.

### Gradio demo

Run:

```bash
python gradio_demo.py
```

This launches the current UI prototype.

## Current Limitations

- The repository mixes notebooks, scripts, saved adapters, and committed result artifacts.
- There is no single pinned environment file for the full LLaMA and PEFT workflow.
- Several experiment scripts use hard-coded relative paths and assume local files outside the repository root.
- The Gradio demo is not yet connected to the real fine-tuned adapters.
- Prefix-Tuning outputs are present, but the main evaluation notebook does not currently include them in the comparison figures.

## Coursework Context

This repository was created for academic coursework and is intended to document the implemented experiments, saved artifacts, and evaluation outputs for the movie review sentiment analysis project.
