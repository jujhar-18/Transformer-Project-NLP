"""Gradient styled Gradio UI; run after installing requirements and training model."""
import gradio as gr
from predict import predict_with_resolution

def classify(text):
    if not text or not text.strip():
        return "", "", "", "Please enter a complaint first."
    result = predict_with_resolution(text)
    rec = result["recommendation"]
    return (result["category"].replace("_", " ").title(),
            f"{result['confidence']:.1%}", rec["department"], rec["resolution"])

CSS = """
.gradio-container { background: linear-gradient(135deg,#eef2ff,#fdf2f8,#ecfeff) !important; }
.hero { padding:24px; border-radius:18px; color:#fff;
  background:linear-gradient(110deg,#2563eb,#7c3aed,#db2777); margin-bottom:16px; }
"""

with gr.Blocks(css=CSS, theme=gr.themes.Soft()) as demo:
    gr.HTML('<div class="hero"><h1>💬 Intelligent Complaint Assistant</h1>'
            '<p>Describe the issue to find its likely category and support team.</p></div>')
    complaint = gr.Textbox(label="Your complaint", lines=5,
                           placeholder="Example: I was charged twice for the same purchase...")
    gr.Examples([
        ["I was charged twice for the same purchase on my credit card."],
        ["My credit report shows an account that does not belong to me."],
        ["There are unauthorized withdrawals from my bank account."]
    ], inputs=complaint)
    button = gr.Button("Classify complaint", variant="primary")
    category = gr.Textbox(label="Predicted category")
    confidence = gr.Textbox(label="Confidence")
    department = gr.Textbox(label="Recommended department")
    resolution = gr.Textbox(label="Suggested next step", lines=3)
    button.click(classify, complaint, [category, confidence, department, resolution])

if __name__ == "__main__":
    demo.launch()
