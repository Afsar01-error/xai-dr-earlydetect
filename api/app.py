from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import torch
import cv2
import numpy as np
from PIL import Image
import io
import base64
from pathlib import Path

from models.dr_classifier import DRClassifier
from preprocessing.image_processor import RetinalPreprocessor
from xai.explanation_generator import XAIGenerator

app = FastAPI(title="XAI-DR EarlyDetect API", version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = None
preprocessor = None
xai_generator = None

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    global model, preprocessor, xai_generator
    
    print(f"Loading model on {device}...")
    model = DRClassifier(num_classes=5, pretrained=True)
    model.to(device)
    model.eval()
    
    preprocessor = RetinalPreprocessor(img_size=512)
    xai_generator = XAIGenerator(model, device=device)
    
    print("Model loaded successfully!")

@app.get("/")
async def root():
    return {
        "message": "XAI-DR EarlyDetect API",
        "version": "1.0.0",
        "status": "running"
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "device": str(device),
        "model_loaded": model is not None
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Predict DR severity and generate explanations"""
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        image_np = np.array(image)
        
        # Preprocess
        input_tensor = preprocessor.preprocess(image_np).to(device)
        
        # Get prediction
        predicted_class, confidence, probs = model.predict(input_tensor)
        
        # Generate XAI explanation
        explanation = xai_generator.generate_explanation(image_np, input_tensor)
        
        # Convert visualization to base64
        vis_image = explanation['visualization']
        _, buffer = cv2.imencode('.png', cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
        vis_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return JSONResponse(content={
            "success": True,
            "prediction": {
                "class_id": int(predicted_class),
                "class_name": xai_generator.dr_classes[predicted_class],
                "confidence": float(confidence),
                "all_probabilities": probs.tolist()
            },
            "explanation": {
                "visualization": f"data:image/png;base64,{vis_base64}",
                "heatmap_available": True
            },
            "message": "Analysis complete"
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)