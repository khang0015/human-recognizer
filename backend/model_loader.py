import numpy as np
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import os

# ================== EfficientNet Model ==================
class EfficientNetModel:
    def __init__(self, model_path: str, num_classes: int = 40):
        self.model_path = model_path
        self.num_classes = num_classes
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def load_model(self):
        # Create EfficientNetV2-S model
        model = models.efficientnet_v2_s(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, self.num_classes)
        )
        
        # Load checkpoint
        if os.path.exists(self.model_path):
            ckpt = torch.load(self.model_path, map_location=self.device, weights_only=False)
            if "model_state" in ckpt:
                model.load_state_dict(ckpt["model_state"])
            else:
                model.load_state_dict(ckpt)
        
        model = model.to(self.device)
        model.eval()
        self.model = model
        return model
    
    def predict(self, image_np: np.ndarray) -> Tuple[int, float]:
        if self.model is None:
            raise ValueError("Model not loaded")
            
        # Convert numpy to PIL
        from PIL import Image
        image_pil = Image.fromarray(image_np)
        
        # Apply transform
        input_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
        return predicted.item(), confidence.item()

# ================== RegNet Model ==================
class BlockX(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(BlockX, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=stride, padding=1, groups=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.conv3 = nn.Conv2d(out_channels, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        # shortcut
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        return self.relu(out + identity)

class BlockY(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(BlockY, self).__init__()

        bottleneck = out_channels // 2

        self.conv1 = nn.Conv2d(in_channels, bottleneck, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(bottleneck)

        self.conv2 = nn.Conv2d(bottleneck, bottleneck, 3, stride=stride, padding=1, groups=bottleneck, bias=False)
        self.bn2 = nn.BatchNorm2d(bottleneck)

        self.conv3 = nn.Conv2d(bottleneck, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        # shortcut
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        return self.relu(out + identity)

def make_stage(block, in_channels, out_channels, depth, stride):
    layers = []
    layers.append(block(in_channels, out_channels, stride=stride))
    for _ in range(depth - 1):
        layers.append(block(out_channels, out_channels, stride=1))
    return nn.Sequential(*layers)

class RegNet(nn.Module):
    def __init__(self, name, in_channels=3, num_classes=40):
        super().__init__()
        
        MODELS = {
            "RegNetY-200MF":  dict(block=BlockY, depths=[1, 1, 4, 7], widths=[24, 56, 152, 368]),
            "RegNetY-400MF":  dict(block=BlockY, depths=[2, 2, 7, 12], widths=[48, 104, 208, 440]),
            "RegNetY-800MF":  dict(block=BlockY, depths=[2, 4, 14, 14], widths=[56, 112, 280, 608]),
            "RegNetX-400MF":  dict(block=BlockX, depths=[1, 3, 9, 6], widths=[32, 64, 160, 384]),
        }
        
        cfg = MODELS[name]
        block = cfg["block"]
        depths = cfg["depths"]
        widths = cfg["widths"]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, widths[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True)
        )

        self.stage1 = make_stage(block, widths[0], widths[0], depths[0], stride=1)
        self.stage2 = make_stage(block, widths[0], widths[1], depths[1], stride=2)
        self.stage3 = make_stage(block, widths[1], widths[2], depths[2], stride=2)
        self.stage4 = make_stage(block, widths[2], widths[3], depths[3], stride=2)

        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(widths[3], num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.avg(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

class RegNetModel:
    def __init__(self, model_path: str, num_classes: int = 40):
        self.model_path = model_path
        self.num_classes = num_classes
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
        
    def load_model(self):
        model = RegNet("RegNetY-400MF", in_channels=3, num_classes=self.num_classes)
        
        if os.path.exists(self.model_path):
            ckpt = torch.load(self.model_path, map_location=self.device)
            model.load_state_dict(ckpt['model_state'])
        
        model = model.to(self.device)
        model.eval()
        self.model = model
        return model
    
    def predict(self, image_np: np.ndarray) -> Tuple[int, float]:
        if self.model is None:
            raise ValueError("Model not loaded")
            
        # Convert numpy to PIL
        from PIL import Image
        image_pil = Image.fromarray(image_np)
        
        # Apply transform
        input_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
        return predicted.item(), confidence.item()

# ================== ConvNeXtV2 Model ==================
def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape), requires_grad=True)
        self.bias = nn.Parameter(torch.zeros(normalized_shape), requires_grad=True)
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise ValueError(f"not support data format '{self.data_format}'")
        self.normalized_shape = (normalized_shape,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            mean = x.mean(1, keepdim=True)
            var = (x - mean).pow(2).mean(1, keepdim=True)
            x = (x - mean) / torch.sqrt(var + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x

class GRN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        Gx = torch.norm(x, p=2, dim=(1,2), keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x

class Block(nn.Module):
    def __init__(self, dim, drop_path=0.):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.grn = GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1) # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2) # (N, H, W, C) -> (N, C, H, W)
        x = input + self.drop_path(x)
        return x

class ConvNeXtV2(nn.Module):
    def __init__(self, in_chans=3, num_classes=1000,
                 depths=[3, 3, 9, 3], dims=[96, 192, 384, 768],
                 drop_path_rate=0.15, head_init_scale=1.
                 ):
        super().__init__()
        self.depths = depths
        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first")
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                    LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                    nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        dp_rates=[x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[Block(dim=dims[i], drop_path=dp_rates[cur + j]) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.head = nn.Linear(dims[-1], num_classes)

        self.apply(self._init_weights)
        self.head.weight.data.mul_(head_init_scale)
        self.head.bias.data.mul_(head_init_scale)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def forward_features(self, x):
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        return self.norm(x.mean([-2, -1]))

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x

def convnextv2_nano(num_classes: int):
    model = ConvNeXtV2(depths=[2, 2, 8, 2], dims=[80, 160, 320, 640], num_classes=num_classes)
    return model

class ConvNeXtV2Model:
    def __init__(self, model_path: str, num_classes: int = 40):
        self.model_path = model_path
        self.num_classes = num_classes
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def load_model(self):
        model = convnextv2_nano(num_classes=self.num_classes)
        
        if os.path.exists(self.model_path):
            model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        
        model = model.to(self.device)
        model.eval()
        self.model = model
        return model
    
    def predict(self, image_np: np.ndarray) -> Tuple[int, float]:
        if self.model is None:
            raise ValueError("Model not loaded")
            
        # Convert numpy to PIL
        from PIL import Image
        image_pil = Image.fromarray(image_np)
        
        # Apply transform
        input_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
        return predicted.item(), confidence.item()

# ================== Multi-Model Loader ==================
class MultiModelLoader:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.efficientnet_model = None
        self.regnet_model = None
        self.convnextv2_model = None
        
        # Định nghĩa các class names
        self.class_names = [
            "applauding", "blowing_bubbles", "brushing_teeth", "cleaning_the_floor", 
            "climbing", "cooking", "cutting_trees", "cutting_vegetables", "drinking", 
            "feeding_a_horse", "fishing", "fixing_a_bike", "fixing_a_car", "gardening", 
            "holding_an_umbrella", "jumping", "looking_through_a_microscope", 
            "looking_through_a_telescope", "playing_guitar", "playing_violin", 
            "pouring_liquid", "pushing_a_cart", "reading", "phoning", "riding_a_bike", 
            "riding_a_horse", "rowing_a_boat", "running", "shooting_an_arrow", 
            "smoking", "taking_photos", "texting_message", "throwing_frisby", 
            "using_a_computer", "walking_the_dog", "washing_dishes", "watching_TV", 
            "waving_hands", "writing_on_a_board", "writing_on_a_book"
        ]
        
    def load_models(self):
        try:
            # Load EfficientNet
            self.efficientnet_model = EfficientNetModel("model/efficientnetv2s_8124.pth")
            self.efficientnet_model.load_model()
            print("✅ EfficientNet model loaded successfully!")
        except Exception as e:
            print(f"⚠️ Warning: Could not load EfficientNet model - {str(e)}")
            
        try:
            # Load RegNet
            self.regnet_model = RegNetModel("model/best_regnet.pth")
            self.regnet_model.load_model()
            print("✅ RegNet model loaded successfully!")
        except Exception as e:
            print(f"⚠️ Warning: Could not load RegNet model - {str(e)}")
            
        try:
            # Load ConvNeXtV2
            self.convnextv2_model = ConvNeXtV2Model("model/best_model_colab_convnextv2.pth")
            self.convnextv2_model.load_model()
            print("✅ ConvNeXtV2 model loaded successfully!")
        except Exception as e:
            print(f"⚠️ Warning: Could not load ConvNeXtV2 model - {str(e)}")
    
    def predict_all(self, image_np: np.ndarray) -> Dict:
        results = {}
        
        # EfficientNet prediction
        if self.efficientnet_model:
            try:
                class_idx, confidence = self.efficientnet_model.predict(image_np)
                results["efficientnet"] = {
                    "class": self.class_names[class_idx],
                    "confidence": confidence,
                    "class_index": class_idx
                }
            except Exception as e:
                results["efficientnet"] = {"error": str(e)}
        
        # RegNet prediction  
        if self.regnet_model:
            try:
                class_idx, confidence = self.regnet_model.predict(image_np)
                results["regnet"] = {
                    "class": self.class_names[class_idx],
                    "confidence": confidence,
                    "class_index": class_idx
                }
            except Exception as e:
                results["regnet"] = {"error": str(e)}
        
        # ConvNeXtV2 prediction
        if self.convnextv2_model:
            try:
                class_idx, confidence = self.convnextv2_model.predict(image_np)
                results["convnextv2"] = {
                    "class": self.class_names[class_idx],
                    "confidence": confidence,
                    "class_index": class_idx
                }
            except Exception as e:
                results["convnextv2"] = {"error": str(e)}
        
        return results

# Global instance
multi_model_loader = MultiModelLoader()