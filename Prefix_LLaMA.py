import torch
import pandas as pd
import numpy as np
import glob
from tqdm import tqdm

from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, EarlyStoppingCallback
from huggingface_hub import login

from peft import PrefixTuningConfig, get_peft_model, TaskType, PeftModel
from trl import SFTTrainer, SFTConfig

# =========================================================
# 1. login
# =========================================================
login()

# =========================================================
# 2. load model
# =========================================================
MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
).to("cuda")

base_model.config.use_cache = False

# =========================================================
# 3. Prefix Tuning
# =========================================================
peft_config = PrefixTuningConfig(
    task_type=TaskType.CAUSAL_LM,
    num_virtual_tokens=20
)

model = get_peft_model(base_model, peft_config)
model.print_trainable_parameters()

# =========================================================
# 4. data
# =========================================================
train_df = pd.read_csv("../data/small_train_clean.csv", encoding="utf-8-sig")
val_df   = pd.read_csv("../data/small_val_clean.csv", encoding="utf-8-sig")
test_df  = pd.read_csv("../data/small_test_clean.csv", encoding="utf-8-sig")

# =========================================================
# 5. chat_template
# =========================================================
def preprocess(df):
    dataset = []

    for t, l in zip(df["text"], df["label"]):
        label_text = "Positive" if l == 1 else "Negative"

        prompt = [
            {
                "role": "user",
                "content": f"""Classify sentiment. Choose exactly one label: Positive or Negative.
Return ONLY the label.

Input: {t}"""
            }
        ]

        completion = [
            {
                "role": "assistant",
                "content": label_text
            }
        ]

        dataset.append({
            "prompt": prompt,
            "completion": completion
        })

    return Dataset.from_list(dataset)

train_dataset = preprocess(train_df)
val_dataset   = preprocess(val_df)

# =========================================================
# 6. training config
# =========================================================
training_args = SFTConfig(
    output_dir="./prefix_llama",

    max_length=512,

    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,

    per_device_eval_batch_size=8,

    num_train_epochs=5,

    learning_rate=2e-4,

    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=5,

    logging_steps=50,

    fp16=True,
    report_to="none",

    metric_for_best_model="eval_loss",
    greater_is_better=False,
    
    gradient_checkpointing=False,
    completion_only_loss=True,
)

# =========================================================
# 7. trainer
# =========================================================
trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    args=training_args,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

# =========================================================
# 8. train
# =========================================================
trainer.train()

# =========================================================
# 9. inference function
# =========================================================
def predict(model, tokenizer, text):

    prompt = [
        {
            "role": "user",
            "content": f"""Classify sentiment. Choose exactly one label: Positive or Negative.
Return ONLY the label.

Input: {text}"""
        }
    ]
    
    inputs = tokenizer.apply_chat_template(
        prompt,
        return_tensors="pt",
        add_generation_prompt=True
    ).to(model.device)
    
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = output[0][input_len:]
    
    decoded = tokenizer.decode(generated, skip_special_tokens=True)
    
    pred = decoded.strip().lower()

    if "positive" in pred:
        return 1
    elif "negative" in pred:
        return 0
    else:
        print(f"[{pred}]")
        return -1

# =========================================================
# 10. evaluate accuracy
# =========================================================
def evaluate_accuracy_batch(model, tokenizer, df, batch_size=8):

    model.eval()

    correct = 0
    total = 0

    texts = df["text"].tolist()
    labels = df["label"].tolist()

    for i in range(0, len(df), batch_size):

        batch_texts = texts[i:i+batch_size]
        batch_labels = labels[i:i+batch_size]

        preds = [predict(model, tokenizer, t) for t in batch_texts]

        for p, gt in zip(preds, batch_labels):
            if p == gt:
                correct += 1
            total += 1

    return correct / total

# =========================================================
# 11. choose best checkpoint by accuracy
# =========================================================
ckpts = sorted(glob.glob("./prefix_llama/checkpoint-*"))

best_acc = -1
best_ckpt = None

print("\n Evaluating checkpoints with Accuracy...\n")

for ckpt in ckpts:

    print(f"Evaluating: {ckpt}")

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
    ).to("cuda")

    model = PeftModel.from_pretrained(base_model, ckpt).to("cuda")
    model.eval()

    acc = evaluate_accuracy_batch(model, tokenizer, val_df, batch_size=8)

    print(f"ACC = {acc:.4f}\n")

    if acc > best_acc:
        best_acc = acc
        best_ckpt = ckpt
    
    del model
    torch.cuda.empty_cache()

print("\n====================")
print("BEST CHECKPOINT:", best_ckpt)
print("BEST ACC:", best_acc)
print("====================")

# =========================================================
# 12. save FULL merged model for deployment
# =========================================================
SAVE_PATH = "./prefix_adapter"

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
).to("cuda")

model = PeftModel.from_pretrained(base_model, best_ckpt).to("cuda")
model.eval()

model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)

print(f"Adapter saved to {SAVE_PATH}")

# =========================================================
# 12. test inference
# =========================================================
preds = []

for text in tqdm(test_df["text"], desc="Testing"):
    preds.append(predict(model, tokenizer, text))

test_df["pred"] = preds

# =========================================================
# 14. save results
# =========================================================
test_df.to_excel("Prefix_LLaMA_predictions.xlsx", index=False)

print("Done! Saved to Prefix_LLaMA_predictions.xlsx")