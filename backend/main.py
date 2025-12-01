from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
from PIL import Image
import io
import base64
from typing import Dict
from model_loader import multi_model_loader
import uvicorn

app = FastAPI(title="Action Recognition API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models on startup
try:
    multi_model_loader.load_models()
    print("✅ All models loaded successfully!")
except Exception as e:
    print(f"⚠️  Warning: Could not load models - {str(e)}")
    print("   Using mock predictions until models are available")


@app.get("/")
async def root():
    return {
        "message": "Action Recognition API",
        "status": "running", 
        "models": {
            "efficientnet": "Loaded" if multi_model_loader.efficientnet_model else "Not loaded",
            "regnet": "Loaded" if multi_model_loader.regnet_model else "Not loaded",
            "convnextv2": "Loaded" if multi_model_loader.convnextv2_model else "Not loaded"
        },
        "endpoints": {
            "/predict": "POST - Upload image for action recognition"
        }
    }

@app.post("/api/predict")
async def predict_action(file: UploadFile = File(...)) -> Dict:
    try:
        # Đọc file ảnh
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(image)

        # Dự đoán với 3 mô hình
        try:
            results = multi_model_loader.predict_all(image_np)
        except Exception as predict_error:
            print(f"Prediction error: {predict_error}")
            # Fallback predictions
            results = {
                "efficientnet": {"error": str(predict_error)},
                "regnet": {"error": str(predict_error)},
                "convnextv2": {"error": str(predict_error)}
            }

        # Convert ảnh gốc to base64
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG", quality=90)
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

        response_data = {
            "predictions": results,
            "image": f"data:image/jpeg;base64,{img_base64}",
        }

        return JSONResponse(content=response_data)  
    
    except Exception as e:
        print(f"API Error: {str(e)}")  # Debug log
        import traceback
        print(traceback.format_exc())  # Full stack trace
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/health") 
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
