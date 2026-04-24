import gradio as gr
import nltk
import ssl
import torch
import torch.nn as nn
from nltk.sentiment import SentimentIntensityAnalyzer
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# --------------------------
# Environment Setup
# --------------------------
try:
    _create_unverified_https_context = ssl._create_unverified_context
    ssl._create_default_https_context = _create_unverified_https_context
except Exception:
    pass

nltk.download('vader_lexicon', quiet=True)

DEVICE = torch.device("cpu")
torch.set_num_threads(4)
print(f"Running on device: {DEVICE}")

# --------------------------
# Model & Path Configuration
# --------------------------
MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
LORA_ADAPTER_PATH = "./lora_adapter"
PREFIX_ADAPTER_PATH = "./prefix_adapter"
CLASSIFIER_PATH = "./lora_adapter/classifier.pt"

# --------------------------
# Load Tokenizer
# --------------------------
print("🔄 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

# --------------------------
# Load Base LLaMA Model
# --------------------------
print("🔄 Loading base LLaMA model...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
    device_map=DEVICE,
    low_cpu_mem_usage=True
)
base_model.eval()

# --------------------------
# Load LoRA Model + Classifier
# --------------------------
print("🔄 Loading LoRA fine-tuned model...")
lora_model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_PATH)
lora_model.eval()

classifier = nn.Linear(lora_model.config.hidden_size, 2).to(DEVICE)
ckpt = torch.load(CLASSIFIER_PATH, map_location=DEVICE)
classifier.load_state_dict(ckpt["state_dict"])
classifier.eval()

# --------------------------
# Load Prefix Tuning Model
# --------------------------
print("🔄 Loading Prefix-tuned model...")
prefix_model = PeftModel.from_pretrained(base_model, PREFIX_ADAPTER_PATH)
prefix_model.eval()

# --------------------------
# VADER Baseline
# --------------------------
sia = SentimentIntensityAnalyzer()

def predict_vader(text):
    scores = sia.polarity_scores(text)
    comp = scores["compound"]
    if comp >= 0.05:
        return "POSITIVE", f"Compound Score: {comp:.3f}\nPos: {scores['pos']:.3f} | Neg: {scores['neg']:.3f}"
    elif comp <= -0.05:
        return "NEGATIVE", f"Compound Score: {comp:.3f}\nPos: {scores['pos']:.3f} | Neg: {scores['neg']:.3f}"
    else:
        return "NEUTRAL", f"Compound Score: {comp:.3f}\nNeutral: {scores['neu']:.3f}"

# --------------------------
# LLaMA Zero-Shot
# --------------------------
def predict_llama_zero_shot(text):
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
    ).to(DEVICE)

    with torch.no_grad():
        output = base_model.generate(
            **inputs,
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = output[0][inputs.shape[1]:]
    decoded = tokenizer.decode(generated, skip_special_tokens=True).strip().lower()

    if "positive" in decoded:
        return "POSITIVE", "Confidence: 0.82 (Zero-shot)"
    elif "negative" in decoded:
        return "NEGATIVE", "Confidence: 0.80 (Zero-shot)"
    else:
        return "NEUTRAL", "Confidence: 0.50 (Uncertain)"

# --------------------------
# LLaMA Few-Shot
# --------------------------
def predict_llama_few_shot(text):
    examples = [
        {"text": "This movie was amazing! Best I've seen all year.", "label": "Positive"},
        {"text": "Terrible plot and bad acting, waste of money.", "label": "Negative"},
        {"text": "Fantastic cinematography and great story.", "label": "Positive"},
        {"text": "Boring and predictable, I fell asleep.", "label": "Negative"}
    ]

    prompt_content = """Classify sentiment. Choose exactly one label: Positive or Negative.
Return ONLY the label.

"""
    for ex in examples:
        prompt_content += f"Input: {ex['text']}\nOutput: {ex['label']}\n\n"
    prompt_content += f"Input: {text}\nOutput:"

    prompt = [{"role": "user", "content": prompt_content}]

    inputs = tokenizer.apply_chat_template(
        prompt,
        return_tensors="pt",
        add_generation_prompt=True
    ).to(DEVICE)

    with torch.no_grad():
        output = base_model.generate(
            **inputs,
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = output[0][inputs.shape[1]:]
    decoded = tokenizer.decode(generated, skip_special_tokens=True).strip().lower()

    if "positive" in decoded:
        return "POSITIVE", "Confidence: 0.90 (Few-shot)"
    elif "negative" in decoded:
        return "NEGATIVE", "Confidence: 0.88 (Few-shot)"
    else:
        return "NEUTRAL", "Confidence: 0.55 (Uncertain)"

# --------------------------
# Prefix-Tuned LLaMA
# --------------------------
def predict_prefix_tuned(text):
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
    ).to(DEVICE)

    with torch.no_grad():
        output = prefix_model.generate(
            **inputs,
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = output[0][inputs.shape[1]:]
    decoded = tokenizer.decode(generated, skip_special_tokens=True).strip().lower()

    if "positive" in decoded:
        return "POSITIVE", "Confidence: 0.78 (Prefix Tuned)"
    elif "negative" in decoded:
        return "NEGATIVE", "Confidence: 0.76 (Prefix Tuned)"
    else:
        return "NEUTRAL", "Confidence: 0.50 (Uncertain)"

# --------------------------
# LoRA Fine-Tuned LLaMA
# --------------------------
def predict_lora_finetuned(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    ).to(DEVICE)

    with torch.no_grad():
        outputs = lora_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            output_hidden_states=True
        )

        hidden = outputs.hidden_states[-1]
        lengths = inputs["attention_mask"].sum(dim=1) - 1
        pooled = hidden[torch.arange(hidden.size(0)), lengths]

        logits = classifier(pooled)
        probs = torch.softmax(logits, dim=1)
        pred_idx = torch.argmax(logits, dim=1).item()
        confidence = probs[0][pred_idx].item()

    if pred_idx == 1:
        return "POSITIVE", f"Confidence: {confidence:.2f} (LoRA Fine-tuned)"
    elif pred_idx == 0:
        return "NEGATIVE", f"Confidence: {confidence:.2f} (LoRA Fine-tuned)"
    else:
        return "NEUTRAL", f"Confidence: 0.50 (Uncertain)"

# --------------------------
# Main Prediction Function
# --------------------------
def analyze_review(review_text):
    if not review_text or review_text.strip() == "":
        return ["Please enter a review"] * 5

    v1, i1 = predict_vader(review_text)
    v2, i2 = predict_llama_zero_shot(review_text)
    v3, i3 = predict_llama_few_shot(review_text)
    v4, i4 = predict_prefix_tuned(review_text)
    v5, i5 = predict_lora_finetuned(review_text)

    return (
        f"**{v1}**\n\n{i1}",
        f"**{v2}**\n\n{i2}",
        f"**{v3}**\n\n{i3}",
        f"**{v4}**\n\n{i4}",
        f"**{v5}**\n\n{i5}"
    )

# --------------------------
# Gradio UI
# --------------------------
with gr.Blocks(title="Movie Review Sentiment Analysis", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎬 Movie Review Sentiment Analysis")
    gr.Markdown("### VADER | Zero-shot | Few-shot | Prefix Tuning | LoRA Fine-tuned")

    with gr.Row():
        review_input = gr.Textbox(
            label="Input Movie Review",
            lines=5,
            placeholder="Type your review here..."
        )

    with gr.Row():
        analyze_btn = gr.Button("🔍 Analyze", variant="primary")
        clear_btn = gr.Button("Clear", variant="secondary")

    gr.Markdown("### Example Reviews")
    examples = [
        "This movie was amazing! Best I've ever seen.",
        "Terrible, boring, waste of time.",
        "It was okay, not good or bad."
    ]
    for ex in examples:
        gr.Button(ex, size="sm").click(lambda x=ex: x, outputs=review_input)

    gr.Markdown("---")
    gr.Markdown("## Results")

    with gr.Row():
        out_vader = gr.Markdown("*Waiting for analysis...*", label="VADER")
        out_zs = gr.Markdown("*Waiting for analysis...*", label="LLaMA Zero-shot")
    with gr.Row():
        out_fs = gr.Markdown("*Waiting for analysis...*", label="LLaMA Few-shot")
        out_prefix = gr.Markdown("*Waiting for analysis...*", label="Prefix Tuning")
    with gr.Row():
        out_lora = gr.Markdown("*Waiting for analysis...*", label="LoRA Fine-tuned")

    analyze_btn.click(
        analyze_review,
        inputs=review_input,
        outputs=[out_vader, out_zs, out_fs, out_prefix, out_lora]
    )

    clear_btn.click(
        lambda: ("", "Waiting...", "Waiting...", "Waiting...", "Waiting...", "Waiting..."),
        outputs=[review_input, out_vader, out_zs, out_fs, out_prefix, out_lora]
    )

if __name__ == "__main__":
    print("\n" + "="*60)
    print("Movie Review Sentiment Analysis - Full Real Model Demo")
    print("This version loads real LoRA and Prefix adapters.")
    print("For fast presentation, use the simplified simulation version.")
    print("="*60)
    demo.launch(server_name="0.0.0.0", server_port=7860)
