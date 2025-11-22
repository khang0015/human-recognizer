import numpy as np
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import torchvision.models as models
from pose_extractor import PoseExtractor
import cv2 
from PIL import Image

class ViTBlock(nn.Module):
    def __init__(self, dim=2048, depth=2, heads=4, mlp_dim=4096):
        super(ViTBlock, self).__init__()
        self.encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=mlp_dim,
                dropout=0.1,
                batch_first=True
            ) for _ in range(depth)
        ])

    def forward(self, x):
        for enc in self.encoder:
            x = enc(x)
        return x

class ConViT_PoseHybrid(nn.Module):
    def __init__(self, num_classes=40, pose_dim=132):
        super(ConViT_PoseHybrid, self).__init__()

        # Backbone CNN: ResNet50 pretrained ImageNet
        base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.feature_extractor = nn.Sequential(*list(base_model.children())[:-2])  # bỏ FC layer

        # ViT 14x14
        self.vit1 = ViTBlock(dim=2048, depth=2, heads=4)
        # ViT 7x7
        self.reduce = nn.AdaptiveAvgPool2d((7,7))
        self.vit2 = ViTBlock(dim=2048, depth=2, heads=4)

        # Global Pool
        self.pool = nn.AdaptiveAvgPool2d((1,1))

        # Pose branch (MLP)
        self.pose_fc = nn.Sequential(
            nn.Linear(pose_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU()
        )

        # Fusion + classifier
        self.fc = nn.Linear(2048 + 256, num_classes)

    def forward(self, x, pose_vec):
        # x: ảnh [B,3,H,W], pose_vec: [B,132]
        feat = self.feature_extractor(x)      # [B,2048,14,14]

        # ViT1 (14x14 -> 196 tokens)
        b, c, h, w = feat.shape
        tokens = feat.flatten(2).permute(0,2,1)  # [B,196,2048]
        tokens = self.vit1(tokens)
        feat = tokens.permute(0,2,1).view(b,c,h,w)

        # ViT2 (7x7 -> 49 tokens)
        feat_reduced = self.reduce(feat)
        tokens = feat_reduced.flatten(2).permute(0,2,1) # [B,49,2048]
        tokens = self.vit2(tokens)
        feat = tokens.permute(0,2,1).view(b,c,7,7)

        # Global Pool
        pooled = self.pool(feat).view(b, -1)   # [B,2048]

        # Pose vector branch
        pose_feat = self.pose_fc(pose_vec)     # [B,256]

        # Fusion
        fused = torch.cat([pooled, pose_feat], dim=1)  # [B,2048+256]

        # Classifier
        out = self.fc(fused)
        return out

class ConViT_Hybrid(nn.Module):
    def __init__(self, num_classes=40):
        super(ConViT_Hybrid, self).__init__()

        # Backbone CNN: ResNet50 pretrained ImageNet
        base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.feature_extractor = nn.Sequential(*list(base_model.children())[:-2])  # bỏ FC layer

        # ViT 14x14
        self.vit1 = ViTBlock(dim=2048, depth=2, heads=4)
        # ViT 7x7
        self.reduce = nn.AdaptiveAvgPool2d((7,7))
        self.vit2 = ViTBlock(dim=2048, depth=2, heads=4)

        # Global Pool
        self.pool = nn.AdaptiveAvgPool2d((1,1))

        # Fusion + classifier (now only uses pooled features)
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x):
        # x: ảnh [B,3,H,W]
        feat = self.feature_extractor(x)      # [B,2048,14,14]

        # ViT1 (14x14 -> 196 tokens)
        b, c, h, w = feat.shape
        tokens = feat.flatten(2).permute(0,2,1)  # [B,196,2048]
        tokens = self.vit1(tokens)
        feat = tokens.permute(0,2,1).view(b,c,h,w)

        # ViT2 (7x7 -> 49 tokens)
        feat_reduced = self.reduce(feat)
        tokens = feat_reduced.flatten(2).permute(0,2,1) # [B,49,2048]
        tokens = self.vit2(tokens)
        feat = tokens.permute(0,2,1).view(b,c,7,7)

        # Global Pool
        pooled = self.pool(feat).view(b, -1)   # [B,2048]

        # Classifier
        out = self.fc(pooled)
        return out
    
class ActionClassificationModel:
    def __init__(self, model_path: str = None, model_path_pose: str = None):
        self.model_path = model_path
        self.model_path_pose = model_path_pose
        self.model = None
        self.model_pose = None
        self.pose_extractor = PoseExtractor()
        # Stanford 40 Actions Dataset labels
        self.class_names = [
            "applauding",
            "blowing_bubbles",
            "brushing_teeth",
            "cleaning_the_floor",
            "climbing",
            "cooking",
            "cutting_trees",
            "cutting_vegetables",
            "drinking",
            "feeding_a_horse",
            "fishing",
            "fixing_a_bike",
            "fixing_a_car",
            "gardening",
            "holding_an_umbrella",
            "jumping",
            "looking_through_a_microscope",
            "looking_through_a_telescope",
            "playing_guitar",
            "playing_violin",
            "pouring_liquid",
            "pushing_a_cart",
            "reading",
            "phoning",
            "riding_a_bike",
            "riding_a_horse",
            "rowing_a_boat",
            "running",
            "shooting_an_arrow",
            "smoking",
            "taking_photos",
            "texting_message",
            "throwing_frisby",
            "using_a_computer",
            "walking_the_dog",
            "washing_dishes",
            "watching_TV",
            "waving_hands",
            "writing_on_a_board",
            "writing_on_a_book"
        ]
        
        if self.model_path:
            try:
                self.load_model()
                print(f"Model loaded from {self.model_path}")
            except Exception as e:
                print(f"Failed to load model from {self.model_path}: {e}")
                
        if self.model_path_pose:
            try:
                self.load_model_with_pose()
                print(f"Pose model loaded from {self.model_path_pose}")
            except Exception as e:
                print(f"Failed to load pose model from {self.model_path_pose}: {e}")
    
    def load_model(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = ConViT_Hybrid(num_classes=len(self.class_names))
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def load_model_with_pose(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_pose = ConViT_PoseHybrid(num_classes=len(self.class_names), pose_dim=66)
        self.model_pose.load_state_dict(torch.load(self.model_path_pose, map_location=self.device))
        self.model_pose.to(self.device)
        self.model_pose.eval()

    def get_transform(self):
        transform = transforms.Compose([
            transforms.Resize((448,448)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        return transform
    
    def predict(self, image: np.ndarray, pose: np.ndarray = None, use_pose: bool = False) -> Tuple[str, float]:
        
    
        if use_pose:
            if self.model_pose is None:
                raise ValueError("Model pose chưa được load.")
            # Chuyển đổi numpy array thành PIL Image
            if isinstance(image, np.ndarray):
                if image.dtype != np.uint8:
                    image_uint8 = (image * 255).astype(np.uint8)
                else:
                    image_uint8 = image.copy()
                image_pil = Image.fromarray(image_uint8)
            
            # Áp dụng transform cho ảnh
            transform = self.get_transform()
            input_tensor = transform(image_pil).unsqueeze(0)  # Thêm batch dimension
            input_tensor = input_tensor.to(self.device)
            
            # Extract pose keypoints nếu không được cung cấp
            if pose is None:
                # Chuyển RGB sang BGR cho OpenCV
                image_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)
                # SỬA: Gọi hàm static method đúng cách
                pose = PoseExtractor.extract_pose_keypoints(image_bgr)
            
            # Đảm bảo pose có đúng shape (66,) và chuyển sang tensor
            if pose.shape[0] != 66:
                raise ValueError(f"Pose shape không hợp lệ: {pose.shape}, mong đợi (66,)")
            
            pose_tensor = torch.from_numpy(pose).float().unsqueeze(0)  # Thêm batch dimension
            pose_tensor = pose_tensor.to(self.device)
            
            # Inference với cả ảnh và pose
            with torch.no_grad():
                outputs = self.model_pose(input_tensor, pose_tensor)
                probabilities = F.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
                predicted_class = self.class_names[predicted.item()]
                confidence_score = confidence.item()
        else:
            if self.model is None:
                raise ValueError("Model chưa được load.")
             # Chuyển đổi numpy array thành PIL Image nếu cần
            if isinstance(image, np.ndarray):
                if image.dtype != np.uint8:
                    image = (image * 255).astype(np.uint8)
                image = Image.fromarray(image)
            
            # Áp dụng transform
            transform = self.get_transform()
            input_tensor = transform(image).unsqueeze(0)  # Thêm batch dimension
            input_tensor = input_tensor.to(self.device)
            
            # Inference
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = F.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
                predicted_class = self.class_names[predicted.item()]
                confidence_score = confidence.item()

        return predicted_class, confidence_score
    


_model_instance = None
def get_model(model_path: str = None, model_path_pose: str = None) -> ActionClassificationModel:
    """
    Get or create model instance (singleton pattern)
    """
    global _model_instance
    if _model_instance is None:
        _model_instance = ActionClassificationModel(model_path, model_path_pose)
    return _model_instance