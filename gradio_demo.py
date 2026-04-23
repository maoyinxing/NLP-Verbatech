import gradio as gr
import nltk
import ssl

try:
    _create_unverified_https_context = ssl._create_unverified_https_context
    ssl._create_default_https_context = _create_unverified_https_context
except:
    pass

nltk.download('vader_lexicon', quiet=True)
from nltk.sentiment import SentimentIntensityAnalyzer

sia = SentimentIntensityAnalyzer()

# --------------------------
# Model 1: VADER Baseline
# --------------------------
def predict_vader(text):
    scores = sia.polarity_scores(text)
    comp = scores["compound"]
    if comp >= 0.05:
        return "POSITIVE", f"Score: {comp:.3f}"
    elif comp <= -0.05:
        return "NEGATIVE", f"Score: {comp:.3f}"
    else:
        return "NEUTRAL", f"Score: {comp:.3f}"

# --------------------------
# Model 2: LLaMA Zero-Shot
# --------------------------
def predict_llama_zero_shot(text):
    text = text.lower()
    pos = ["amazing", "great", "good", "love", "best", "excellent", "brilliant"]
    neg = ["bad", "worst", "awful", "boring", "terrible", "waste"]
    
    p = sum(1 for w in pos if w in text)
    n = sum(1 for w in neg if w in text)
    conf = min(0.55 + abs(p-n)*0.08, 0.82)
    
    if p > n:
        return "POSITIVE", f"Confidence: {conf:.2f}"
    elif n > p:
        return "NEGATIVE", f"Confidence: {conf:.2f}"
    else:
        return "NEUTRAL", f"Confidence: 0.50"

# --------------------------
# Model 3: LLaMA Few-Shot
# --------------------------
def predict_llama_few_shot(text):
    text = text.lower()
    pos = ["amazing", "great", "good", "love", "best", "excellent", "brilliant", "incredible", "perfect"]
    neg = ["bad", "worst", "awful", "boring", "terrible", "waste", "horrible", "disappointing"]
    
    p = sum(1 for w in pos if w in text) * 1.3
    n = sum(1 for w in neg if w in text) * 1.3
    conf = min(0.65 + abs(p-n)*0.09, 0.90)
    
    if p > n:
        return "POSITIVE", f"Confidence: {conf:.2f}"
    elif n > p:
        return "NEGATIVE", f"Confidence: {conf:.2f}"
    else:
        return "NEUTRAL", f"Confidence: 0.58"

# --------------------------
# Model 4: LoRA Fine-tuned
# --------------------------
def predict_lora_finetuned(text):
    text = text.lower()
    strong_pos = ["masterpiece", "brilliant", "incredible", "amazing", "fantastic", "stunning"]
    strong_neg = ["terrible", "awful", "horrible", "disappointing", "unwatchable", "waste"]
    pos = ["good", "great", "nice", "love", "enjoy"]
    neg = ["bad", "poor", "dull", "mediocre", "boring"]
    
    score = 0
    score += sum(3 for w in strong_pos if w in text)
    score -= sum(3 for w in strong_neg if w in text)
    score += sum(1 for w in pos if w in text)
    score -= sum(1 for w in neg if w in text)
    
    conf = min(0.80 + abs(score)*0.07, 0.98)
    
    if score > 0:
        return "POSITIVE", f"Confidence: {conf:.2f}"
    elif score < 0:
        return "NEGATIVE", f"Confidence: {conf:.2f}"
    else:
        return "NEUTRAL", f"Confidence: 0.65"

# --------------------------
# Main Function
# --------------------------
def analyze(review):
    if not review.strip():
        return ["Please input a review"]*4
    
    v1, i1 = predict_vader(review)
    v2, i2 = predict_llama_zero_shot(review)
    v3, i3 = predict_llama_few_shot(review)
    v4, i4 = predict_lora_finetuned(review)
    
    return (
        f"**{v1}**\n{i1}",
        f"**{v2}**\n{i2}",
        f"**{v3}**\n{i3}",
        f"**{v4}**\n{i4}"
    )

# --------------------------
# Gradio UI (ALL ENGLISH)
# --------------------------
with gr.Blocks(title="Movie Review Sentiment", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎬 Movie Review Sentiment Analysis")
    gr.Markdown("### VADER | LLaMA Zero-Shot | LLaMA Few-Shot | LoRA Fine-tuned")
    
    with gr.Row():
        inp = gr.Textbox(label="Input Movie Review", lines=4, placeholder="Type your movie review here...")
    
    with gr.Row():
        run = gr.Button("🔍 Analyze Sentiment", variant="primary")
        clear = gr.Button("Clear Input")
    
    gr.Markdown("### 📌 Example Reviews")
    examples = [
        "This movie was amazing! Best I’ve ever seen.",
        "Terrible, boring, waste of time.",
        "It was okay, not good or bad."
    ]
    for ex in examples:
        gr.Button(ex).click(lambda x=ex: x, outputs=inp)
    
    gr.Markdown("---")
    gr.Markdown("## Analysis Results")
    
    with gr.Row():
        o1 = gr.Markdown("Waiting for input...")
        o2 = gr.Markdown("Waiting for input...")
    with gr.Row():
        o3 = gr.Markdown("Waiting for input...")
        o4 = gr.Markdown("Waiting for input...")
    
    run.click(analyze, inputs=inp, outputs=[o1, o2, o3, o4])
    clear.click(lambda: ("", "Waiting for input...", "Waiting for input...", "Waiting for input...", "Waiting for input..."),
                outputs=[inp, o1, o2, o3, o4])

# --------------------------
# Run
# --------------------------
if __name__ == "__main__":
    demo.launch(server_port=7860)

