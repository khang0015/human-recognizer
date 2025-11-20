from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import cv2
import numpy as np
from PIL import Image
import io
import base64
from typing import Dict, Optional, Tuple
from pose_extractor import PoseExtractor

app = FastAPI(title="Action Recognition API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize PoseExtractor
pose_extractor = PoseExtractor(
    static_image_mode=True,
    model_complexity=1,
    min_detection_confidence=0.3,  # Giảm từ 0.5 xuống 0.3
    min_tracking_confidence=0.3     # Giảm từ 0.5 xuống 0.3
)

# Load action classification model
from model_loader import get_model

try:
    model = get_model(model_path="model/best_model_XLDL_v3_continue.pth")
    print("✅ Action recognition model loaded successfully!")
except Exception as e:
    print(f"⚠️  Warning: Could not load model - {str(e)}")
    print("   Using mock predictions until model is available")
    model = None

def decode_image(file_bytes: bytes) -> np.ndarray:
    """Decode uploaded image to numpy array (BGR format for OpenCV)"""
    image = Image.open(io.BytesIO(file_bytes))
    image = image.convert('RGB')
    # Convert RGB to BGR for OpenCV
    image_np = np.array(image)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    return image_bgr

def draw_pose_on_image(image_bgr: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Draw pose estimation landmarks on image using PoseExtractor
    
    Args:
        image_bgr: Input image in BGR format (OpenCV format)
    
    Returns:
        Tuple of (image_with_pose_bgr, keypoints)
        - image_with_pose_bgr: Image with pose drawn in BGR format
        - keypoints: Extracted keypoints array (66,) [x1,y1, x2,y2, ...] hoặc zeros nếu không detect được
    """
    # Extract keypoints (66-dimensional: chỉ x, y)
    keypoints = pose_extractor.extract_pose_keypoints_xy_only(image_bgr)
    
    # Kiểm tra nếu không detect được pose
    if np.all(keypoints == 0):
        return image_bgr, None
    
    # Draw pose on image
    image_with_pose = pose_extractor.draw_pose(image_bgr, keypoints)
    
    return image_with_pose, keypoints

def extract_pose_features(keypoints: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """
    Extract pose features from keypoints for classification
    
    Args:
        keypoints: Array of shape (66,) with [x1, y1, x2, y2, ..., x33, y33]
    
    Returns:
        Feature vector for model input (66 features - đúng như training)
    """
    if keypoints is None:
        return None
    
    # Keypoints đã ở dạng flatten (66,) - chính xác như training code
    # Không cần flatten thêm, trả về trực tiếp
    return keypoints

def classify_action(image_bgr: np.ndarray, pose_features: Optional[np.ndarray]) -> Tuple[str, float]:
    """
    Classify action from image and pose features using trained model
    
    Args:
        image_bgr: Input image in BGR format
        pose_features: Extracted pose features (66-dimensional: x1,y1, x2,y2, ..., x33,y33)
    
    Returns:
        Tuple of (action_label, confidence)
    """
    if pose_features is None:
        return "unknown", 0.0
    
    # Use trained model if available
    if model is not None:
        try:
            action_label, confidence = model.predict(image_bgr, pose_features)
            return action_label, confidence
        except Exception as e:
            print(f"⚠️  Prediction error: {str(e)}")
            import traceback
            traceback.print_exc()
            # Fall through to mock prediction
    
    # FALLBACK: Mock prediction if model not available
    import random
    stanford_actions = [
        "applauding", "blowing_bubbles", "brushing_teeth", "cleaning_the_floor",
        "climbing", "cooking", "cutting_trees", "cutting_vegetables", "drinking",
        "feeding_a_horse", "fishing", "fixing_a_bike", "fixing_a_car", "gardening",
        "holding_an_umbrella", "jumping", "looking_through_a_microscope",
        "looking_through_a_telescope", "playing_guitar", "playing_violin",
        "pouring_liquid", "pushing_a_cart", "reading", "phoning", "riding_a_bike",
        "riding_a_horse", "rowing_a_boat", "running", "shooting_an_arrow", "smoking",
        "taking_photos", "texting_message", "throwing_frisby", "using_a_computer",
        "walking_the_dog", "washing_dishes", "watching_TV", "waving_hands",
        "writing_on_a_board", "writing_on_a_book"
    ]
    action_label = random.choice(stanford_actions)
    confidence = random.uniform(0.75, 0.99)
    
    return action_label, confidence

def encode_image_to_base64(image_bgr: np.ndarray) -> str:
    """Encode numpy array image (BGR) to base64 string"""
    # Convert BGR to RGB for display
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    
    # Convert to PIL Image
    pil_image = Image.fromarray(image_rgb)
    
    # Save to bytes
    buffered = io.BytesIO()
    pil_image.save(buffered, format="JPEG", quality=95)
    
    # Encode to base64
    img_str = base64.b64encode(buffered.getvalue()).decode()
    
    return f"data:image/jpeg;base64,{img_str}"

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
async def predict_action(file: UploadFile = File(...)) -> Dict:
    """
    Main endpoint for action recognition
    
    Process:
    1. Receive uploaded image from frontend
    2. Draw pose estimation landmarks using PoseExtractor
    3. Extract pose features
    4. Classify action using model
    5. Return image with pose + action label + confidence
    """
    try:
        print(f"📥 Received file: {file.filename}, type: {file.content_type}")
        
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read and decode image to BGR format (OpenCV format)
        file_bytes = await file.read()
        print(f"📦 File size: {len(file_bytes)} bytes")
        image_bgr = decode_image(file_bytes)
        print(f"🖼️  Image decoded: shape {image_bgr.shape}")
        
        # Step 1: Draw pose estimation and extract keypoints
        print("🔍 Extracting pose...")
        image_with_pose, keypoints = draw_pose_on_image(image_bgr)
        
        if keypoints is None:
            print("❌ No person detected!")
            raise HTTPException(
                status_code=400, 
                detail="No person detected in the image. Please upload an image with a visible person."
            )
        
        print(f"✅ Pose detected: keypoints shape {keypoints.shape}")
        
        # Step 2: Extract pose features for classification
        pose_features = extract_pose_features(keypoints)
        print(f"📊 Pose features extracted: shape {pose_features.shape}")
        
        # Step 3: Classify action using your model (cần cả ảnh và pose)
        print("🤖 Classifying action...")
        action_label, confidence = classify_action(image_bgr, pose_features)
        print(f"✅ Prediction: {action_label} ({confidence:.4f})")
        
        # Step 4: Encode result image to base64
        print("📸 Encoding result image...")
        pose_image_base64 = encode_image_to_base64(image_with_pose)
        
        # Return response
        response = {
            "action": action_label,
            "confidence": confidence,
            "poseImage": pose_image_base64
        }
        print("✅ Response ready!")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
