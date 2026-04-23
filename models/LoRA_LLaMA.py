import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from tqdm import tqdm

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from transformers.modeling_outputs import SequenceClassifierOutput
from huggingface_hub import login

from peft import LoraConfig, get_peft_model, TaskType

from sklearn.metrics import accuracy_score, f1_score

# =========================================================
# 1. login
# =========================================================
login()

# =========================================================
# 2. load backbone (NO LM HEAD)
# =========================================================
MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.padding_side = "left"
tokenizer.pad_token = tokenizer.eos_token

backbone = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    device_map="auto"
)

# =========================================================
# 3. LoRA
# =========================================================
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)

backbone = get_peft_model(backbone, peft_config)

# =========================================================
# 4. classification head model
# =========================================================
class LlamaForClassification(nn.Module):
    def __init__(self, backbone, hidden_size):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(hidden_size, 2)

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
    
        hidden = outputs.hidden_states[-1]   # ✔ correct
    
        lengths = attention_mask.sum(dim=1) - 1
        pooled = hidden[torch.arange(hidden.size(0)), lengths]
    
        logits = self.classifier(pooled)
    
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
    
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits
        )

model = LlamaForClassification(backbone, backbone.config.hidden_size)

# =========================================================
# 5. data
# =========================================================
train_df = pd.read_csv("../data/small_train_clean.csv", encoding="utf-8-sig")
val_df   = pd.read_csv("../data/small_val_clean.csv", encoding="utf-8-sig")
test_df  = pd.read_csv("../data/small_test_clean.csv", encoding="utf-8-sig")

def preprocess(df):
    return Dataset.from_dict({
        "text": df["text"].tolist(),
        "labels": df["label"].tolist()
    })

train_dataset = preprocess(train_df)
val_dataset   = preprocess(val_df)

# =========================================================
# 6. tokenize
# =========================================================
def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=256
    )

train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset   = val_dataset.map(tokenize, batched=True)

train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# =========================================================
# 7. metrics
# =========================================================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="macro")
    }

# =========================================================
# 8. training args (CE early stop)
# =========================================================
training_args = TrainingArguments(
    output_dir="./lora_llama",

    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,

    per_device_eval_batch_size=8,

    num_train_epochs=5,
    learning_rate=2e-5,

    eval_strategy="epoch",
    save_strategy="no",

    load_best_model_at_end=False,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    logging_steps=50,

    fp16=True,
    report_to="none",
)

# =========================================================
# 9. trainer
# =========================================================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

# =========================================================
# 10. train
# =========================================================
trainer.train()

SAVE_PATH = "./lora_adapter"
os.makedirs(SAVE_PATH, exist_ok=True)

model.backbone.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)

print("✅ LoRA adapter saved")

# 单独保存 classifier
torch.save({
    "state_dict": model.classifier.state_dict(),
    "num_labels": 2
}, "./lora_adapter/classifier.pt")

# =========================================================
# 11. inference
# =========================================================
model.eval()
def predict(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    ).to(model.backbone.device)

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    return torch.argmax(logits, dim=1).item()

# =========================================================
# 12. test
# =========================================================
preds = []
for text in tqdm(test_df["text"], desc="Testing"):
    preds.append(predict(text))

test_df["pred"] = preds
test_df.to_excel("LoRA_LLaMA_predictions.xlsx", index=False)

print("✅ Done!")