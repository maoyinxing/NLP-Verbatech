import gradio as gr
import nltk
import ssl

try:
    _create_unverified_https_context = ssl._create_unverified_context
    ssl._create_default_https_context = _create_unverified_https_context
except:
    pass

nltk.download('vader_lexicon')
from nltk.sentiment import SentimentIntensityAnalyzer

# ====================== 1. Baseline: VADER ======================
sia = SentimentIntensityAnalyzer()

def predict_vader(text):
    score = sia.polarity_scores(text)
    return "Positive" if score["compound"] >= 0.05 else "Negative"

# ====================== 2. Zero-shot LLaMA (Mock) ======================
def predict_llama_zero_shot(text):
    return "Positive" if "good" in text.lower() or "great" in text.lower() else "Negative"

# ====================== 3. Prefix LLaMA (Mock) ======================
def predict_llama_prefix(text):
    return "Positive" if "love" in text.lower() or "best" in text.lower() else "Negative"

# ====================== 4. LoRA-LLaMA Fine-tuned (Mock) ======================
def predict_llama_lora(text):
    return "Positive" if any(word in text.lower() for word in ["good", "great", "love", "best"]) else "Negative"

# ====================== All models ======================
def predict_all(text):
    vader = predict_vader(text)
    llama_zero = predict_llama_zero_shot(text)
    llama_prefix = predict_llama_prefix(text)
    llama_lora = predict_llama_lora(text)
    return vader, llama_zero, llama_prefix, llama_lora

# ====================== Interface ======================
with gr.Blocks(title="Sentiment Analysis Demo") as demo:
    gr.Markdown("# Movie Review Sentiment Analysis")
    gr.Markdown("Models: VADER | Zero-shot LLaMA | Prefix LLaMA | LoRA-LLaMA Fine-tuned")

    text_input = gr.Textbox(label="Enter your movie review")
    btn = gr.Button("Analyze Sentiment")

    with gr.Row():
        out_vader = gr.Textbox(label="VADER (Baseline)")
        out_zs = gr.Textbox(label="LLaMA Zero-Shot")
        out_prefix = gr.Textbox(label="LLaMA Prefix")
        out_lora = gr.Textbox(label="LoRA-LLaMA (Fine-tuned)")

    btn.click(
        fn=predict_all,
        inputs=text_input,
        outputs=[out_vader, out_zs, out_prefix, out_lora]
    )

if __name__ == "__main__":
    demo.launch()
