# VerbaTech
Jiakai Liu (z5546523), 

Yinxing Mao (z5606534), 

Yuyang Ren (z5528139), 

Jiahan  Li (z5603535), 

Jiangxin Li (z5571380)

# Movie Review Sentiment Analysis Using Rule-Based and LLaMA-Based Models


This project performs binary sentiment analysis on English movie reviews. The goal is to classify each review as either positive or negative, compare a simple rule-based baseline with LLaMA-based methods, and provide saved evaluation outputs for reporting.

The repository currently contains data preprocessing notebooks, a VADER baseline, LLaMA zero-shot and few-shot inference, Prefix Tuning, LoRA fine-tuning, saved PEFT adapters, prediction files, evaluation plots, and a lightweight Gradio interface.

## Task

The task is binary movie review sentiment classification:

- `1`: positive
- `0`: negative

The main comparison includes:

- VADER rule-based baseline
- LLaMA 3.2-3B zero-shot prompting
- LLaMA 3.2-3B few-shot prompting
- Prefix-Tuned LLaMA
- LoRA-Tuned LLaMA with a classification head

## Repository Structure

```text
NLP-Verbatech/
├── baseline/
│   └── vader_baseline.ipynb
├── dataset/
│   ├── dataset_processing.ipynb
│   └── processed/
│       ├── imdb_train_clean.csv
│       ├── imdb_val_clean.csv
│       ├── imdb_test_clean.csv
│       ├── rt_train_clean.csv
│       ├── rt_val_clean.csv
│       ├── rt_test_clean.csv
│       ├── merged_train_clean.csv
│       ├── merged_val_clean.csv
│       ├── merged_test_clean.csv
│       ├── small_train_clean.csv
│       ├── small_val_clean.csv
│       └── small_test_clean.csv
├── evaluation/
│   └── llama_evaluation.ipynb
├── models/
│   ├── LLaMA.py
│   ├── Prefix_LLaMA.py
│   └── LoRA_LLaMA.py
├── prefix_adapter/
├── lora_adapter/
│   ├── adapter_model.safetensors
│   ├── adapter_config.json
│   ├── classifier.pt
│   └── tokenizer files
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

## Dataset

The project uses two public movie review datasets:

- IMDb Movie Reviews
- Rotten Tomatoes Movie Review dataset

The preprocessing notebook `dataset/dataset_processing.ipynb` standardises both datasets into the same `text` and `label` format. It also applies lightweight cleaning, including lowercasing, removing HTML line breaks, and normalising whitespace.

The full processed dataset splits are:

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| IMDb | 40,000 | 5,000 | 5,000 |
| Rotten Tomatoes | 8,530 | 1,066 | 1,066 |
| Merged | 48,530 | 6,066 | 6,066 |

All full splits are balanced between positive and negative labels.

### Small Training Subset

For the LLaMA experiments, the project uses the `small_*` CSV files instead of the full merged dataset. This was done to reduce training time, GPU memory pressure, and overall compute cost.

The small dataset files are stored in `dataset/processed/`:

| File | Samples | Negative | Positive |
| --- | ---: | ---: | ---: |
| `small_train_clean.csv` | 12,000 | 6,000 | 6,000 |
| `small_val_clean.csv` | 1,500 | 750 | 750 |
| `small_test_clean.csv` | 1,500 | 750 | 750 |

These files are the main datasets used by the LLaMA zero-shot, few-shot, Prefix Tuning, LoRA fine-tuning, and LLaMA evaluation workflows.

## Methods

### VADER Baseline

The VADER baseline is implemented in `baseline/vader_baseline.ipynb`.

It:

- loads `dataset/processed/merged_test_clean.csv`
- calculates a VADER `compound` sentiment score for each review
- predicts positive when `compound >= 0.05`
- predicts negative otherwise
- reports accuracy, precision, recall, and F1-score
- exports predictions and threshold-sensitivity results

Related outputs are stored in `results/baseline/`.

### LLaMA Zero-Shot and Few-Shot

`models/LLaMA.py` evaluates `meta-llama/Llama-3.2-3B-Instruct` using prompt-based classification.

It includes:

- zero-shot prediction, where only the review text and task instruction are provided
- few-shot prediction, where four labelled examples are inserted into the prompt before the test review

The output prediction file is stored under `results/LLaMA/`.

### Prefix Tuning

`models/Prefix_LLaMA.py` fine-tunes LLaMA with PEFT Prefix Tuning.

It:

- loads `meta-llama/Llama-3.2-3B-Instruct`
- adds virtual prefix tokens through `PrefixTuningConfig`
- trains on the small training subset
- selects a checkpoint based on validation accuracy
- saves the trained prefix adapter to `prefix_adapter/`
- exports predictions to `results/Prefix_LLaMA/`

### LoRA Fine-Tuning

`models/LoRA_LLaMA.py` fine-tunes LLaMA using LoRA and a separate binary classification head.

It:

- loads `meta-llama/Llama-3.2-3B-Instruct`
- applies LoRA to the attention projection layers: `q_proj`, `k_proj`, `v_proj`, and `o_proj`
- adds a two-class linear classifier on top of the final hidden state
- trains on the small training subset
- saves the LoRA adapter into `lora_adapter/`
- saves the classifier head separately as `lora_adapter/classifier.pt`
- exports predictions to `results/LoRA_LLaMA/`

The LoRA adapter alone is not enough for inference in this project. The classification head must also be loaded.

## LLaMA Access

The LLaMA experiments require access to:

```text
meta-llama/Llama-3.2-3B-Instruct
```

Before running LLaMA scripts, authenticate with Hugging Face. Recommended options:

```bash
huggingface-cli login
```

or in Python:

```python
from huggingface_hub import login

login()
```


## Loading the LoRA Model for Inference

The LoRA model must be reconstructed from three parts:

- the original LLaMA base model
- the LoRA adapter saved in `lora_adapter/`
- the classifier head saved as `lora_adapter/classifier.pt`

Example loading code:

```python
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
SAVE_PATH = "./lora_adapter"

# LlamaForClassification must match the class definition used in models/LoRA_LLaMA.py.

tokenizer = AutoTokenizer.from_pretrained(SAVE_PATH)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    device_map="auto"
)

backbone = PeftModel.from_pretrained(base_model, SAVE_PATH)

ckpt = torch.load("./lora_adapter/classifier.pt", map_location="cpu")

classifier = nn.Linear(backbone.config.hidden_size, ckpt["num_labels"])
classifier.load_state_dict(ckpt["state_dict"])

model = LlamaForClassification(backbone, backbone.config.hidden_size)
model.classifier = classifier
model.eval()
```

This loading procedure is required because the LoRA adapter stores only the PEFT weights, while the classifier head is a separate PyTorch checkpoint.

## Evaluation

`evaluation/llama_evaluation.ipynb` evaluates and compares five sentiment-analysis approaches on `small_test_clean.csv`, which contains 1,500 balanced samples: 750 positive and 750 negative reviews.

The evaluated models are:

- VADER baseline
- LLaMA 3.2-3B zero-shot
- LLaMA 3.2-3B few-shot
- LoRA-LLaMA 3.2-3B fine-tuned
- Prefix-LLaMA 3.2-3B fine-tuned

The evaluation includes:

- accuracy
- precision
- recall
- F1-score
- confusion matrices
- classification reports
- per-class F1 comparison
- model agreement analysis
- error analysis
- difficulty distribution
- comparison plots

Generated files are stored in `results/evaluation/`.

Current comparison metrics from `results/evaluation/comparison_metrics.csv`:

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| VADER (Baseline) | 0.6887 | 0.6460 | 0.8347 | 0.7283 |
| LLaMA Zero-shot | 0.8473 | 0.9797 | 0.7093 | 0.8229 |
| LLaMA Few-shot | 0.9273 | 0.9638 | 0.8880 | 0.9244 |
| LoRA-LLaMA (Fine-tuned) | 0.9480 | 0.9433 | 0.9533 | 0.9483 |
| Prefix-LLaMA (Fine-tuned) | 0.5300 | 0.5281 | 0.5640 | 0.5455 |

The evaluation outputs include:

- `comparison_metrics.csv`
- `improvement_over_baseline.csv`
- `error_analysis.csv`
- `comparison_bar.png`
- `comparison_radar.png`
- `confusion_matrices.png`
- `per_class_f1.png`
- `improvement_over_baseline.png`
- `metrics_heatmap.png`
- `agreement_matrix.png`
- `difficulty_distribution.png`

The notebook also handles any invalid model output labelled as `-1` by mapping it to the opposite of the ground-truth label, so unclassified predictions are counted as errors rather than ignored.

## Gradio Demo

`gradio_demo.py` provides a user interface for entering a movie review and comparing predictions from five model variants:

- VADER baseline
- LLaMA zero-shot
- LLaMA few-shot
- Prefix-Tuned LLaMA
- LoRA-Tuned LLaMA

The current demo loads the real LLaMA base model, the Prefix adapter from `prefix_adapter/`, the LoRA adapter from `lora_adapter/`, and the LoRA classification head from `lora_adapter/classifier.pt`. VADER is also run through the real NLTK `SentimentIntensityAnalyzer`.

Because the demo loads real LLaMA-based models, it requires access to `meta-llama/Llama-3.2-3B-Instruct` and a machine with enough memory to load the base model and adapters.

Run:

```bash
python gradio_demo.py
```

## How to Run

### Baseline

Install the baseline dependencies:

```bash
uv pip install -r requirements-baseline.txt
```

Then run:

```text
baseline/vader_baseline.ipynb
```

### Dataset Processing

Run:

```text
dataset/dataset_processing.ipynb
```

This notebook expects the raw IMDb dataset in the configured local path and uses the Hugging Face `datasets` library for Rotten Tomatoes.

### LLaMA Scripts

Run the scripts under `models/`:

```bash
python models/LLaMA.py
python models/Prefix_LLaMA.py
python models/LoRA_LLaMA.py
```

Requirements:

- Hugging Face access to `meta-llama/Llama-3.2-3B-Instruct`
- GPU environment with CUDA for fine-tuning
- `torch`
- `transformers`
- `datasets`
- `peft`
- `trl`
- `pandas`
- `scikit-learn`
- `openpyxl`
- `tqdm`

Path note:

- the committed small CSV files are in `dataset/processed/`
- some scripts may still reference `../data/small_*.csv`
- if rerunning locally, update those paths or place copies of the small CSV files where the scripts expect them

## Current Limitations

- The repository is an experiment workspace, not a packaged library.
- Some scripts contain hard-coded relative paths.
- The full LLaMA workflow requires Hugging Face access and GPU resources.
- LoRA inference requires both `lora_adapter/` and `lora_adapter/classifier.pt`.
