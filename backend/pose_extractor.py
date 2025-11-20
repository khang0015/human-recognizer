"""
Pose extraction utilities using MediaPipe
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, List, Tuple


class PoseExtractor:
    """Extract human pose keypoints using MediaPipe."""

    # MediaPipe Pose connections (theo training code)
    POSE_CONNECTIONS = [
        (11, 13), (13, 15),   # tay trái
        (12, 14), (14, 16),   # tay phải
        (11, 12),             # vai
        (23, 24),             # hông
        (11, 23), (12, 24),   # thân
        (23, 25), (25, 27), (27, 29), (29, 31),  # chân trái
        (24, 26), (26, 28), (28, 30), (30, 32)   # chân phải
    ]

    def __init__(
        self,
        static_image_mode: bool = True,
        model_complexity: int = 1,
        enable_segmentation: bool = False,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        """Initialize MediaPipe Pose.

        Args:
            static_image_mode: If True, treats each image independently
            model_complexity: 0=Lite, 1=Full, 2=Heavy
            enable_segmentation: Generate segmentation mask
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
        """
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils

        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            enable_segmentation=enable_segmentation,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        # MediaPipe returns 33 landmarks
        self.num_keypoints = 33

    def extract_keypoints(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract pose keypoints from image.

        Args:
            image: BGR image (OpenCV format)

        Returns:
            Array of shape (33, 3) containing [x, y, visibility] for each keypoint,
            or None if no pose detected
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process
        results = self.pose.process(image_rgb)

        if results.pose_landmarks is None:
            return None

        # Extract landmarks
        landmarks = results.pose_landmarks.landmark
        keypoints = np.array([[lm.x, lm.y, lm.visibility] for lm in landmarks])

        return keypoints

    def extract_pose_keypoints_xy_only(self, image: np.ndarray) -> np.ndarray:
        """
        Extract pose keypoints (x, y only) - đúng như training code.
        Đây là function chính để extract features cho model!
        
        Args:
            image: BGR image (OpenCV format)
        
        Returns:
            Array of shape (66,) chứa [x1, y1, x2, y2, ..., x33, y33],
            or vector zeros (66,) if no pose detected
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process
        results = self.pose.process(image_rgb)
        
        if not results.pose_landmarks:
            return np.zeros((33 * 2,), dtype=np.float32)  # trả về vector 0 nếu không detect được
        
        # Extract chỉ (x, y)
        keypoints = []
        for lm in results.pose_landmarks.landmark:
            keypoints.extend([lm.x, lm.y])
        
        return np.array(keypoints, dtype=np.float32)  # (66,)

    def extract_normalized_keypoints(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract keypoints normalized relative to hip center. This makes the
        representation translation and scale invariant.

        Returns:
            Array of shape (33, 2) with normalized x, y coordinates
        """
        keypoints = self.extract_keypoints(image)

        if keypoints is None:
            return None

        # Get hip center (average of left and right hip)
        # Left hip = 23, Right hip = 24 in MediaPipe
        left_hip = keypoints[23, :2]
        right_hip = keypoints[24, :2]
        hip_center = (left_hip + right_hip) / 2

        # Normalize: subtract hip center
        normalized = keypoints[:, :2] - hip_center

        # Scale normalization: use shoulder-hip distance
        left_shoulder = keypoints[11, :2]
        right_shoulder = keypoints[12, :2]
        shoulder_center = (left_shoulder + right_shoulder) / 2

        torso_length = np.linalg.norm(shoulder_center - hip_center)
        if torso_length > 0:
            normalized = normalized / torso_length

        return normalized

    def draw_pose(
        self, 
        image: np.ndarray, 
        keypoints: Optional[np.ndarray] = None,
        point_color: Tuple[int, int, int] = (255, 0, 0),
        line_color: Tuple[int, int, int] = (0, 255, 0),
        point_radius: int = 3,
        line_thickness: int = 2
    ) -> np.ndarray:
        """
        Draw pose skeleton on image - theo đúng training code.
        Vẽ keypoints màu đỏ, connections màu xanh lá.
        
        Args:
            image: BGR image
            keypoints: Optional pose vector (66,) hoặc sẽ extract từ image
            point_color: Màu của keypoints (BGR) - default: (255, 0, 0) = đỏ
            line_color: Màu của connections (BGR) - default: (0, 255, 0) = xanh lá
            point_radius: Bán kính của keypoint circles
            line_thickness: Độ dày của connection lines
        
        Returns:
            Image with pose drawn (BGR format)
        """
        # Nếu không có keypoints, extract từ image
        if keypoints is None:
            keypoints = self.extract_pose_keypoints_xy_only(image)
            if np.all(keypoints == 0):
                return image
        
        # Copy image để không modify original
        annotated = image.copy()
        h, w = image.shape[:2]
        
        # Convert keypoints thành list of points (pixel coordinates)
        points = []
        for i in range(0, len(keypoints), 2):
            x = int(keypoints[i] * w)
            y = int(keypoints[i + 1] * h)
            points.append((x, y))
        
        # Vẽ connections (xương) trước
        for (i, j) in self.POSE_CONNECTIONS:
            if i < len(points) and j < len(points):
                if points[i] != (0, 0) and points[j] != (0, 0):
                    cv2.line(annotated, points[i], points[j], line_color, line_thickness)
        
        # Vẽ keypoints (điểm) sau để nằm trên connections
        for point in points:
            if point != (0, 0):
                cv2.circle(annotated, point, point_radius, point_color, -1)
        
        return annotated

    def draw_pose_comparison(
        self,
        image: np.ndarray,
        pose_vector: np.ndarray
    ) -> np.ndarray:
        """
        Vẽ pose từ pose vector đã lưu (để visualization/debug).
        Hữu ích khi muốn vẽ lại pose từ .npy files.
        
        Args:
            image: BGR image gốc
            pose_vector: Array (66,) chứa pose keypoints [x1,y1, x2,y2, ...]
        
        Returns:
            Image with pose drawn
        """
        return self.draw_pose(image, pose_vector)

    def __del__(self):
        """Cleanup."""
        if hasattr(self, "pose"):
            self.pose.close()
