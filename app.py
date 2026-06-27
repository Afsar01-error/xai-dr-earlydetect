import gradio as gr
import torch
import numpy as np
from PIL import Image
from models.dr_classifier import DRClassifier
from preprocessing.image_processor import RetinalPreprocessor
from xai.explanation_generator import XAIGenerator
import time
import warnings

warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

print("Loading model...")
model = DRClassifier(num_classes=5, pretrained=True)
model.to(device)
model.eval()
print("Model loaded!")

preprocessor = RetinalPreprocessor(img_size=512)
xai_generator = XAIGenerator(model, device=device)
print("XAI Generator initialized!")

def analyze_retina(image):
    if image is None:
        return None, {"Error": "Please upload an image"}, "No image uploaded"
    
    start_time = time.time()
    
    try:
        image_np = np.array(image)
        input_tensor = preprocessor.preprocess(image_np).to(device)
        pred_class, confidence, probs = model.predict(input_tensor)
        explanation = xai_generator.generate_explanation(image_np, input_tensor)
        
        dr_classes = ['No DR', 'Mild NPDR', 'Moderate NPDR', 'Severe NPDR', 'Proliferative DR']
        results = {
            'Diagnosis': dr_classes[pred_class],
            'Confidence': f"{confidence:.2%}",
            'Processing Time': f"{time.time() - start_time:.2f}s"
        }
        prob_text = "\n".join([f"{dr_classes[i]}: {p:.2%}" for i, p in enumerate(probs)])
        
        return explanation['visualization'], results, prob_text
        
    except Exception as e:
        return None, {"Error": str(e)}, f"Error: {e}"

with gr.Blocks(title="XAI-DR EarlyDetect", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# ?? XAI-DR EarlyDetect\n## Explainable AI for Diabetic Retinopathy Detection")
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(label="Upload Retinal Image", type="pil")
            analyze_btn = gr.Button("?? Analyze Image", variant="primary")
        with gr.Column():
            output_image = gr.Image(label="AI Analysis with Heatmap")
    
    with gr.Row():
        results_json = gr.JSON(label="Diagnosis Results")
        prob_text = gr.Textbox(label="Class Probabilities", lines=5)
    
    analyze_btn.click(fn=analyze_retina, inputs=input_image, outputs=[output_image, results_json, prob_text])
    
    gr.Markdown("### ?? Research prototype. Not for clinical use.")

if __name__ == "__main__":
    print("\n" + "="*50)
    print("Starting Gradio interface...")
    print("Open http://localhost:7860 in your browser")
    print("="*50 + "\n")
    demo.launch(share=False, server_name="127.0.0.1", server_port=7860)
