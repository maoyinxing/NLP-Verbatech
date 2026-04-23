from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import pandas as pd
from huggingface_hub import login
from tqdm import tqdm

# =========================================================
# 1. login
# =========================================================
login()

# =========================================================
# 2. load model
# =========================================================
MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    device_map="auto"
)

model.eval()

# =========================================================
# 3. data
# =========================================================
test_df  = pd.read_csv("../data/small_test_clean.csv", encoding="utf-8-sig")
train_df = pd.read_csv("../data/small_train_clean.csv", encoding="utf-8-sig")

# =========================================================
# 4. few-shot examples
# =========================================================
pos_examples = train_df[train_df["label"] == 1].sample(2, random_state=42)
neg_examples = train_df[train_df["label"] == 0].sample(2, random_state=42)

fewshot_examples = pd.concat([pos_examples, neg_examples]).sample(frac=1, random_state=42)

# =========================================================
# 5. build chat messages
# =========================================================
def build_messages(text, mode="zeroshot"):

    system_prompt = (
        "Classify sentiment. "
        "Choose exactly one label: Positive or Negative. "
        "Return ONLY the label."
    )

    # -------------------------
    # zero-shot
    # -------------------------
    if mode == "zeroshot":
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text}
        ]

    # -------------------------
    # few-shot
    # -------------------------
    messages = [
        {"role": "system", "content": system_prompt}
    ]

    for _, row in fewshot_examples.iterrows():
        label = "Positive" if row["label"] == 1 else "Negative"

        messages.append({
            "role": "user",
            "content": row["text"]
        })

        messages.append({
            "role": "assistant",
            "content": label
        })

    # final query
    messages.append({
        "role": "user",
        "content": text
    })

    return messages

# =========================================================
# 6. unified predict
# =========================================================
def predict(text, mode="zeroshot"):

    messages = build_messages(text, mode)

    inputs = tokenizer.apply_chat_template(
        messages,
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
    
    decoded = tokenizer.decode(generated, skip_special_tokens=True).lower()

    if "positive" in decoded:
        return 1
    elif "negative" in decoded:
        return 0
    else:
        print(f"[{decoded}]")
        return -1

# =========================================================
# 7. zero-shot inference
# =========================================================
zeroshot_preds = []

for text in tqdm(test_df["text"], desc="Zero-shot"):
    zeroshot_preds.append(predict(text, mode="zeroshot"))

test_df["zeroshot_pred"] = zeroshot_preds

# =========================================================
# 8. few-shot inference
# =========================================================
fewshot_preds = []

for text in tqdm(test_df["text"], desc="Few-shot"):
    fewshot_preds.append(predict(text, mode="fewshot"))

test_df["fewshot_pred"] = fewshot_preds

# =========================================================
# 9. save
# =========================================================
test_df.to_excel("LLaMA_predictions.xlsx", index=False)

print("Done! Saved to LLaMA_predictions.xlsx")