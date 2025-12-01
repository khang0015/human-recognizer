from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import cv2
import numpy as np
from PIL import Image
import io
import base64
from typing import Dict, Optional, Tuple
from pose_extractor import PoseExtractor
from model_loader import get_model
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

try:
    model_loader = get_model(model_path="models/model_XLDL_no_pose.pth", model_path_pose="models/model_XLDL_pose.pth")
    print("✅ Action recognition model loaded successfully!")
except Exception as e:
    print(f"⚠️  Warning: Could not load model - {str(e)}")
    print("   Using mock predictions until model is available")
    model_loader = None


@app.get("/")
async def root():
    return {
        "message": "Action Recognition API",
        "status": "running",
        "endpoints": {
            "/predict": "POST - Upload image for action recognition"
        }
    }

@app.post("/api/predict")
async def predict_action(file: UploadFile = File(...), draw_pose: bool = Form(default=True)) -> Dict:
    try:
        # Kiểm tra model_loader có tồn tại không
        if model_loader is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
            
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(image)

        # Dự đoán với error handling
        try:
            predicted_action, confidence = model_loader.predict(image_np, use_pose=False)
        except Exception as predict_error:
            print(f"Prediction error: {predict_error}")
            # Fallback prediction
            predicted_action = "unknown"
            confidence = 0.0

        # Convert RGB to BGR for OpenCV
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        # Extract keypoints (33, 3) - [x, y, visibility]
        try:
            pose_extractor = PoseExtractor()
            keypoints = pose_extractor.extract_keypoints(image_bgr)
        except Exception as pose_error:
            print(f"Pose extraction error: {pose_error}")
            keypoints = None
        
        if keypoints is not None:
            try:
                # Vẽ skeleton lên ảnh
                image_with_pose = PoseExtractor.draw_from_keypoints(image_bgr, keypoints)
                # Convert back to RGB for PIL
                image_with_pose_rgb = cv2.cvtColor(image_with_pose, cv2.COLOR_BGR2RGB)
                # Convert to PIL Image để encode
                pose_image_pil = Image.fromarray(image_with_pose_rgb)
            except Exception as draw_error:
                print(f"Pose drawing error: {draw_error}")
                pose_image_pil = image
        else:
            # Nếu không detect được pose, dùng ảnh gốc
            pose_image_pil = image

        # Convert ảnh gốc to base64
        buffered_original = io.BytesIO()
        image.save(buffered_original, format="JPEG", quality=90)
        original_img_base64 = base64.b64encode(buffered_original.getvalue()).decode('utf-8')

        # Convert ảnh có pose to base64
        buffered_pose = io.BytesIO()
        pose_image_pil.save(buffered_pose, format="JPEG", quality=90)
        pose_img_base64 = base64.b64encode(buffered_pose.getvalue()).decode('utf-8')

        response_data = {
            "action": predicted_action,
            "confidence": float(confidence),
            "pose_image": f"data:image/jpeg;base64,{original_img_base64}",
        }
    
        if draw_pose and keypoints is not None:
            response_data["pose_image"] = f"data:image/jpeg;base64,{pose_img_base64}"
            

        return JSONResponse(content=response_data)  
    
    except Exception as e:
        print(f"API Error: {str(e)}")  # Debug log
        import traceback
        print(traceback.format_exc())  # Full stack trace
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")@app.get("/health")

@app.get("/health") 
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
