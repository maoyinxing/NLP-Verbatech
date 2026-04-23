from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import pandas as pd
from huggingface_hub import login
from tqdm import tqdm

# --------------------------
# 1. 登录 HuggingFace
# --------------------------
login()

# --------------------------
# 2. 加载模型
# --------------------------
MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    device_map="auto"
)

model.eval()

# --------------------------
# 3. 数据
# --------------------------
test_df  = pd.read_csv("../data/small_test_clean.csv", encoding="utf-8-sig")
train_df = pd.read_csv("../data/small_train_clean.csv", encoding="utf-8-sig")

# --------------------------
# 4. few-shot examples
# --------------------------
pos_examples = train_df[train_df["label"] == 1].sample(2, random_state=42)
neg_examples = train_df[train_df["label"] == 0].sample(2, random_state=42)
fewshot_examples = pd.concat([pos_examples, neg_examples]).sample(frac=1, random_state=42)

# --------------------------
# 5. Prompt builder
# --------------------------
def build_prompt(text, mode="zeroshot"):

    base_instruction = """### Instruction:
Classify sentiment. Choose exactly one label: Positive or Negative.
Return ONLY the label.
"""

    if mode == "zeroshot":
        prompt = base_instruction + f"""

### Input:
{text}

### Output:
"""
        return prompt

    # few-shot
    prompt = base_instruction + "\n"

    for _, row in fewshot_examples.iterrows():
        label = "Positive" if row["label"] == 1 else "Negative"

        prompt += f"""### Input:
{row['text']}

### Output:
{label}

"""

    prompt += f"""### Input:
{text}

### Output:
"""
    return prompt


# --------------------------
# 6. ⭐ unified predict function
# --------------------------
def predict(text, mode="zeroshot"):

    prompt = build_prompt(text, mode)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    decoded = tokenizer.decode(output[0], skip_special_tokens=True)

    pred_text = decoded.split("### Output:")[-1].strip().lower()

    # --------------------------
    # label mapping
    # --------------------------
    if "positive" in pred_text:
        return 1
    elif "negative" in pred_text:
        return 0
    else:
        return -1


# --------------------------
# 7. Zero-shot inference
# --------------------------
zeroshot_preds = []

for text in tqdm(test_df["text"], desc="Zero-shot"):
    zeroshot_preds.append(predict(text, mode="zeroshot"))

test_df["zeroshot_pred"] = zeroshot_preds


# --------------------------
# 8. Few-shot inference
# --------------------------
fewshot_preds = []

for text in tqdm(test_df["text"], desc="Few-shot"):
    fewshot_preds.append(predict(text, mode="fewshot"))

test_df["fewshot_pred"] = fewshot_preds


# --------------------------
# 9. 保存
# --------------------------
test_df.to_excel("LLaMA_predictions.xlsx", index=False)

print("Done! Saved to LLaMA_predictions.xlsx")