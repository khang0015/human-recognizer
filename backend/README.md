# Action Recognition Backend API

FastAPI backend for Human Action Recognition with Pose Estimation using **Stanford 40 Actions Dataset**.

## Features

- ✅ Image upload endpoint
- ✅ MediaPipe pose estimation with custom PoseExtractor class
- ✅ Stanford 40 Actions classification (placeholder for your model)
- ✅ Returns pose-annotated image + prediction
- ✅ CORS enabled for frontend

## Stanford 40 Actions Dataset

This project uses the Stanford 40 Actions Dataset labels:

```
applauding, blowing_bubbles, brushing_teeth, cleaning_the_floor, climbing,
cooking, cutting_trees, cutting_vegetables, drinking, feeding_a_horse,
fishing, fixing_a_bike, fixing_a_car, gardening, holding_an_umbrella,
jumping, looking_through_a_microscope, looking_through_a_telescope,
playing_guitar, playing_violin, pouring_liquid, pushing_a_cart, reading,
phoning, riding_a_bike, riding_a_horse, rowing_a_boat, running,
shooting_an_arrow, smoking, taking_photos, texting_message, throwing_frisby,
using_a_computer, walking_the_dog, washing_dishes, watching_TV, waving_hands,
writing_on_a_board, writing_on_a_book
```

Total: **40 action classes**

## Setup

### 1. Create Virtual Environment

```bash
cd backend
python -m venv venv

# Activate on Windows
.\venv\Scripts\activate

# Activate on Linux/Mac
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Server

```bash
# Development
python main.py

# Or with uvicorn
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Server will run on: `http://localhost:8000`

## API Endpoints

### POST `/api/predict`

Upload image for action recognition.

**Request:**
- Method: `POST`
- Content-Type: `multipart/form-data`
- Body: `file` (image file)

**Response:**
```json
{
  "action": "walking",
  "confidence": 0.95,
  "poseImage": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
}
```

### GET `/`

API information

### GET `/health`

Health check endpoint

## Integration with Your Model

### Step 1: Prepare Your Model

Place your trained model file in the `backend/models/` directory:

```bash
mkdir models
# Copy your model file
# e.g., models/action_classifier.h5
```

### Step 2: Update `model_loader.py`

Edit the `load_model()` method in `model_loader.py`:

```python
def load_model(self):
    import tensorflow as tf
    self.model = tf.keras.models.load_model(self.model_path)
```

### Step 3: Update `predict()` method

Implement actual prediction logic in `model_loader.py`:

```python
def predict(self, pose_features: np.ndarray) -> Tuple[str, float]:
    features = self.preprocess_features(pose_features)
    features = features.reshape(1, -1)
    predictions = self.model.predict(features)
    action_idx = np.argmax(predictions[0])
    confidence = float(predictions[0][action_idx])
    return self.class_names[action_idx], confidence
```

### Step 4: Update `main.py`

Replace the mock `classify_action()` function:

```python
from model_loader import get_model

# Load model at startup
model = get_model(model_path="models/action_classifier.h5")

def classify_action(pose_features: np.ndarray) -> tuple[str, float]:
    return model.predict(pose_features)
```

## Project Structure

```
backend/
├── main.py              # FastAPI application with endpoints
├── pose_extractor.py    # PoseExtractor class for pose estimation
├── model_loader.py      # Model loading and prediction
├── requirements.txt     # Python dependencies
├── README.md           # This file
└── models/             # Your trained models (create this)
    └── action_classifier.h5
```

## Pose Features

The `PoseExtractor` class provides:

- **extract_keypoints()**: Returns (33, 3) array with [x, y, visibility]
  - 33 landmarks × 3 values = **99 features**
  
- **extract_normalized_keypoints()**: Returns (33, 2) normalized coordinates
  - Translation and scale invariant
  - 33 landmarks × 2 values = **66 features**
  - Normalized relative to hip center
  - Scaled by torso length

Choose the appropriate method based on your model's input requirements.

## Testing

### Using curl:

```bash
curl -X POST "http://localhost:8000/api/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@path/to/your/image.jpg"
```

### Using Python requests:

```python
import requests

url = "http://localhost:8000/api/predict"
files = {"file": open("image.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

## Frontend Integration

The frontend is already configured to call this API at `http://localhost:8000/api/predict`.

Make sure:
1. Backend is running on port 8000
2. Frontend is running on port 5000
3. CORS is properly configured (already done in `main.py`)

## Notes

- Uses custom `PoseExtractor` class for pose estimation
- Stanford 40 Actions Dataset labels (40 classes)
- Mock classification until you integrate your model
- Pose features: 99-dimensional (33 landmarks × 3) or 66-dimensional (normalized)
- Images are returned as base64-encoded JPEG
- Input images from frontend are automatically converted to BGR format for OpenCV

## Next Steps

1. Train or load your action classification model
2. Update `model_loader.py` with your model logic
3. Adjust `class_names` to match your action classes
4. Fine-tune pose detection parameters if needed
5. Add error handling and logging as needed
