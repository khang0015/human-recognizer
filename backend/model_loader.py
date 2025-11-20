"""
Model loader module
Replace this with your actual model loading logic
"""

import numpy as np
from typing import Tuple

class ActionClassificationModel:
    """
    Wrapper class for your action classification model
    """
    
    def __init__(self, model_path: str = None):
        """
        Initialize and load your model
        
        Args:
            model_path: Path to your trained model file
        """
        self.model_path = model_path
        self.model = None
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
        
        if model_path:
            self.load_model()
    
    def load_model(self):
        """
        Load your trained PyTorch model (ConViT_PoseHybrid)
        """
        try:
            import torch
            import torch.nn as nn
            import torchvision.models as models
            
            print(f"📦 Loading PyTorch model from {self.model_path}...")
            
            # Define ViT Block
            class ViTBlock(nn.Module):
                """Vision Transformer encoder block đơn giản"""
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
            
            # Define ConViT_PoseHybrid
            class ConViT_PoseHybrid(nn.Module):
                def __init__(self, num_classes=40, pose_dim=66):
                    super(ConViT_PoseHybrid, self).__init__()

                    # Backbone CNN: ResNet50 pretrained ImageNet
                    base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
                    self.feature_extractor = nn.Sequential(*list(base_model.children())[:-2])

                    self.vit1 = ViTBlock(dim=2048, depth=2, heads=4)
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
                    # x: ảnh [B,3,H,W], pose_vec: [B,pose_dim]
                    feat = self.feature_extractor(x)

                    b, c, h, w = feat.shape
                    tokens = feat.flatten(2).permute(0,2,1)
                    tokens = self.vit1(tokens)
                    feat = tokens.permute(0,2,1).view(b,c,h,w)

                    # ViT2 (7x7 -> 49 tokens)
                    feat_reduced = self.reduce(feat)
                    tokens = feat_reduced.flatten(2).permute(0,2,1)
                    tokens = self.vit2(tokens)
                    feat = tokens.permute(0,2,1).view(b,c,7,7)

                    # Global Pool
                    pooled = self.pool(feat).view(b, -1)

                    # Pose vector branch
                    pose_vec = pose_vec.view(pose_vec.size(0), -1)
                    pose_feat = self.pose_fc(pose_vec)

                    # Fusion
                    fused = torch.cat([pooled, pose_feat], dim=1)

                    # Classifier
                    out = self.fc(fused)
                    return out
            
            # Load checkpoint
            checkpoint = torch.load(self.model_path, map_location=torch.device('cpu'))
            
            # Create model instance
            self.model = ConViT_PoseHybrid(num_classes=40, pose_dim=66)
            
            # Load state dict
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            self.model.eval()  # Set to evaluation mode
            
            print(f"✅ PyTorch model loaded successfully!")
            print(f"   Model: ConViT_PoseHybrid")
            print(f"   Device: CPU")
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            raise
    
    def preprocess_features(self, pose_features: np.ndarray) -> np.ndarray:
        """
        Preprocess pose features before feeding to model
        
        Args:
            pose_features: Raw pose landmark features (66 features: x,y only)
        
        Returns:
            Preprocessed features ready for model input
        """
        if pose_features is None:
            return None
        
        # Đảm bảo shape đúng (66,)
        if len(pose_features) != 66:
            raise ValueError(f"Expected 66 features, got {len(pose_features)}")
        
        # TODO: Thêm preprocessing nếu bạn có normalize khi train
        # Ví dụ: nếu bạn đã normalize khi train
        # features = (pose_features - mean) / std
        
        return pose_features
    
    def predict(self, image_bgr: np.ndarray, pose_features: np.ndarray) -> Tuple[str, float]:
        """
        Predict action from image and pose features using PyTorch
        
        Args:
            image_bgr: Input image in BGR format (H, W, 3)
            pose_features: Extracted pose features (66,)
        
        Returns:
            Tuple of (action_label, confidence)
        """
        if pose_features is None or image_bgr is None:
            return "unknown", 0.0
        
        # Preprocess features
        features = self.preprocess_features(pose_features)
        
        if self.model is None:
            # MOCK PREDICTION - không nên xảy ra nếu model đã load
            import random
            action_idx = random.randint(0, len(self.class_names) - 1)
            confidence = random.uniform(0.75, 0.99)
            return self.class_names[action_idx], confidence
        
        import torch
        import torchvision.transforms as transforms
        import cv2
        
        # Preprocess image
        # Resize to 224x224 (ImageNet standard)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_resized = cv2.resize(image_rgb, (224, 224))
        
        # Convert to tensor and normalize (ImageNet mean/std)
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        image_tensor = transform(image_resized).unsqueeze(0)  # (1, 3, 224, 224)
        
        # Convert pose features to tensor
        features_tensor = torch.FloatTensor(features).unsqueeze(0)  # (1, 66)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor, features_tensor)  # ✅ Truyền CẢ ảnh và pose
            probabilities = torch.softmax(outputs, dim=1)
            confidence, action_idx = torch.max(probabilities, dim=1)
            
            action_idx = action_idx.item()
            confidence = confidence.item()
        
        return self.class_names[action_idx], confidence

# Global model instance
_model_instance = None

def get_model(model_path: str = None) -> ActionClassificationModel:
    """
    Get or create model instance (singleton pattern)
    """
    global _model_instance
    if _model_instance is None:
        _model_instance = ActionClassificationModel(model_path)
    return _model_instance
