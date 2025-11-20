# 🚀 Hướng Dẫn Chạy Dự Án Action Recognition

## 📋 Yêu Cầu Hệ Thống

- Python 3.8+ (cho backend)
- Node.js 16+ (cho frontend)
- pip (Python package manager)
- npm (Node.js package manager)

## 🔧 Cài Đặt và Chạy

### 1️⃣ Backend (FastAPI)

```bash
# Di chuyển vào thư mục backend
cd backend

# Tạo virtual environment (khuyến nghị)
python -m venv venv

# Kích hoạt virtual environment
# Windows PowerShell:
.\venv\Scripts\Activate.ps1

# Windows CMD:
.\venv\Scripts\activate.bat

# Linux/Mac:
source venv/bin/activate

# Cài đặt dependencies
pip install -r requirements.txt

# Chạy server
python main.py

# Hoặc dùng uvicorn:
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Backend sẽ chạy tại: **http://localhost:8000**

### 2️⃣ Frontend (React + Vite)

Mở terminal mới:

```bash
# Cài đặt dependencies (nếu chưa)
npm install

# Chạy development server
npm run dev
```

Frontend sẽ chạy tại: **http://localhost:5000**

## 📁 Cấu Trúc Dự Án

```
ActionRecognizer/
├── backend/                    # FastAPI Backend
│   ├── main.py                # API endpoints
│   ├── model_loader.py        # Model loading logic
│   ├── requirements.txt       # Python dependencies
│   └── README.md             # Backend documentation
│
├── client/                    # React Frontend
│   ├── src/
│   │   ├── pages/
│   │   │   └── home.tsx      # Main UI
│   │   └── services/
│   │       └── api.ts        # API service
│   └── index.html
│
└── SETUP.md                  # This file
```

## 🔌 Luồng Hoạt Động

1. **Frontend**: User upload ảnh
2. **Frontend → Backend**: Gửi ảnh qua POST `/api/predict`
3. **Backend**: 
   - Nhận ảnh
   - Vẽ pose estimation (MediaPipe)
   - Trích xuất features từ pose
   - Phân loại hành động (model của bạn)
4. **Backend → Frontend**: Trả về:
   - `action`: Nhãn hành động
   - `confidence`: Độ tin cậy
   - `poseImage`: Ảnh có pose estimation (base64)
5. **Frontend**: Hiển thị kết quả

## 🤖 Tích Hợp Model Của Bạn

### Bước 1: Chuẩn bị model

Đặt file model vào thư mục `backend/models/`:

```bash
mkdir backend/models
# Copy model của bạn vào đây, ví dụ:
# backend/models/action_classifier.h5
```

### Bước 2: Sửa `backend/model_loader.py`

**Ví dụ với TensorFlow/Keras:**

```python
def load_model(self):
    import tensorflow as tf
    self.model = tf.keras.models.load_model(self.model_path)
    print(f"Model loaded from {self.model_path}")
```

**Ví dụ với PyTorch:**

```python
def load_model(self):
    import torch
    self.model = torch.load(self.model_path)
    self.model.eval()
    print(f"Model loaded from {self.model_path}")
```

### Bước 3: Cập nhật hàm `predict()`

```python
def predict(self, pose_features: np.ndarray) -> Tuple[str, float]:
    features = self.preprocess_features(pose_features)
    features = features.reshape(1, -1)
    
    # TensorFlow/Keras
    predictions = self.model.predict(features)
    action_idx = np.argmax(predictions[0])
    confidence = float(predictions[0][action_idx])
    
    return self.class_names[action_idx], confidence
```

### Bước 4: Cập nhật `backend/main.py`

```python
from model_loader import get_model

# Thêm sau dòng khởi tạo MediaPipe
model = get_model(model_path="models/action_classifier.h5")

# Thay thế hàm classify_action:
def classify_action(pose_features: np.ndarray) -> tuple[str, float]:
    return model.predict(pose_features)
```

### Bước 5: Cập nhật danh sách actions

Trong `model_loader.py`, sửa `self.class_names`:

```python
self.class_names = [
    "walking",
    "running",
    "jumping",
    # ... thêm các class của bạn
]
```

## 🧪 Test API

### Dùng curl:

```bash
curl -X POST "http://localhost:8000/api/predict" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@test_image.jpg"
```

### Dùng Python:

```python
import requests

url = "http://localhost:8000/api/predict"
files = {"file": open("test_image.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

### Response mẫu:

```json
{
  "action": "walking",
  "confidence": 0.95,
  "poseImage": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
}
```

## 📊 Features Pose (Input cho Model)

MediaPipe Pose trả về **33 landmarks**, mỗi landmark có 4 giá trị:
- `x`: Tọa độ x (normalized 0-1)
- `y`: Tọa độ y (normalized 0-1)  
- `z`: Độ sâu
- `visibility`: Độ tin cậy (0-1)

**Tổng: 33 × 4 = 132 features**

Bạn có thể preprocessing features này trước khi đưa vào model.

## ⚠️ Lưu Ý

1. **Backend phải chạy trước frontend**
2. **CORS đã được cấu hình** cho localhost:5000 và localhost:5173
3. **Timeout** được set 2 phút để xử lý file lớn
4. **Giới hạn file**: 10MB (có thể thay đổi ở frontend)
5. **Format ảnh**: JPG, PNG

## 🐛 Troubleshooting

### Backend không chạy?
- Kiểm tra Python version: `python --version`
- Kiểm tra dependencies: `pip list`
- Kiểm tra port 8000 có bị chiếm: `netstat -an | findstr 8000`

### Frontend không kết nối backend?
- Kiểm tra backend đang chạy tại http://localhost:8000
- Mở browser console để xem lỗi
- Kiểm tra CORS settings

### Pose không được phát hiện?
- Đảm bảo ảnh có người rõ ràng
- Người trong ảnh không bị che khuất quá nhiều
- Thử giảm `min_detection_confidence` trong `main.py`

## 📚 Tài Liệu Tham Khảo

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [MediaPipe Pose](https://google.github.io/mediapipe/solutions/pose.html)
- [React + Vite](https://vitejs.dev/guide/)

## 💡 Tips

1. Dùng ảnh có người đứng thẳng, rõ ràng để test
2. Model hiện tại là mock - cần tích hợp model thật
3. Có thể điều chỉnh độ dày của pose lines trong MediaPipe
4. Có thể thêm preprocessing cho ảnh trước khi pose detection
5. Có thể cache model để tăng tốc độ

---

**Happy Coding! 🎉**
