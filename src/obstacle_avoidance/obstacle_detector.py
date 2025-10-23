"""
Real-time obstacle detection using OpenCV for drone navigation.

This module implements various computer vision techniques to detect
and classify obstacles in the drone's flight path.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
from loguru import logger


@dataclass
class Obstacle:
    """Represents a detected obstacle with position and properties."""
    center: Tuple[int, int]
    width: int
    height: int
    distance: float
    confidence: float
    obstacle_type: str


class ObstacleDetector:
    """
    Advanced obstacle detection system using multiple CV techniques.
    
    Combines depth estimation, object detection, and motion analysis
    to provide robust obstacle detection for autonomous drone navigation.
    """
    
    def __init__(self, camera_resolution: Tuple[int, int] = (640, 480)):
        """
        Initialize the obstacle detector.
        
        Args:
            camera_resolution: Camera resolution (width, height)
        """
        self.camera_resolution = camera_resolution
        self.depth_estimator = None
        self.motion_history = []
        self.max_history = 10
        
        # Initialize OpenCV detectors
        self._setup_detectors()
        
        logger.info("Obstacle detector initialized")
    
    def _setup_detectors(self):
        """Initialize various OpenCV detection algorithms."""
        # HOG descriptor for pedestrian detection
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        
        # YOLO-style object detection (simplified)
        self.object_classes = ['person', 'car', 'bicycle', 'building', 'tree']
        
        # Edge detection parameters
        self.canny_low = 50
        self.canny_high = 150
        
        # Depth estimation parameters
        self.stereo_bm = cv2.StereoBM_create(numDisparities=16*5, blockSize=15)
    
    def detect_obstacles(self, frame: np.ndarray, depth_map: Optional[np.ndarray] = None) -> List[Obstacle]:
        """
        Detect obstacles in the given frame.
        
        Args:
            frame: Input camera frame
            depth_map: Optional depth information
            
        Returns:
            List of detected obstacles
        """
        obstacles = []
        
        # Convert to grayscale for processing
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. Edge-based obstacle detection
        edge_obstacles = self._detect_edge_obstacles(gray)
        obstacles.extend(edge_obstacles)
        
        # 2. Motion-based detection
        motion_obstacles = self._detect_motion_obstacles(gray)
        obstacles.extend(motion_obstacles)
        
        # 3. Object detection
        object_obstacles = self._detect_objects(frame)
        obstacles.extend(object_obstacles)
        
        # 4. Depth-based detection (if available)
        if depth_map is not None:
            depth_obstacles = self._detect_depth_obstacles(depth_map)
            obstacles.extend(depth_obstacles)
        
        # Filter and merge overlapping detections
        obstacles = self._filter_obstacles(obstacles)
        
        # Update motion history
        self._update_motion_history(gray)
        
        return obstacles
    
    def _detect_edge_obstacles(self, gray: np.ndarray) -> List[Obstacle]:
        """Detect obstacles using edge detection and contour analysis."""
        obstacles = []
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high)
        
        # Morphological operations to close gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:  # Filter small objects
                x, y, w, h = cv2.boundingRect(contour)
                
                # Estimate distance based on size (simplified)
                distance = self._estimate_distance(w, h)
                
                obstacle = Obstacle(
                    center=(x + w//2, y + h//2),
                    width=w,
                    height=h,
                    distance=distance,
                    confidence=min(area / 10000, 1.0),
                    obstacle_type="edge_detected"
                )
                obstacles.append(obstacle)
        
        return obstacles
    
    def _detect_motion_obstacles(self, gray: np.ndarray) -> List[Obstacle]:
        """Detect obstacles using motion analysis."""
        obstacles = []
        
        if len(self.motion_history) < 2:
            return obstacles
        
        # Calculate frame difference
        prev_frame = self.motion_history[-2]
        diff = cv2.absdiff(gray, prev_frame)
        
        # Threshold to get motion mask
        _, motion_mask = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
        
        # Find motion contours
        contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 200:  # Filter small movements
                x, y, w, h = cv2.boundingRect(contour)
                
                obstacle = Obstacle(
                    center=(x + w//2, y + h//2),
                    width=w,
                    height=h,
                    distance=self._estimate_distance(w, h),
                    confidence=min(area / 5000, 1.0),
                    obstacle_type="motion_detected"
                )
                obstacles.append(obstacle)
        
        return obstacles
    
    def _detect_objects(self, frame: np.ndarray) -> List[Obstacle]:
        """Detect specific objects using HOG descriptor."""
        obstacles = []
        
        # Resize frame for better detection
        resized = cv2.resize(frame, (640, 480))
        
        # Detect people
        boxes, weights = self.hog.detectMultiScale(resized, winStride=(8, 8), padding=(8, 8), scale=1.05)
        
        for i, (x, y, w, h) in enumerate(boxes):
            if weights[i] > 0.5:  # Confidence threshold
                # Scale back to original resolution
                scale_x = self.camera_resolution[0] / 640
                scale_y = self.camera_resolution[1] / 480
                
                x = int(x * scale_x)
                y = int(y * scale_y)
                w = int(w * scale_x)
                h = int(h * scale_y)
                
                obstacle = Obstacle(
                    center=(x + w//2, y + h//2),
                    width=w,
                    height=h,
                    distance=self._estimate_distance(w, h),
                    confidence=weights[i],
                    obstacle_type="person"
                )
                obstacles.append(obstacle)
        
        return obstacles
    
    def _detect_depth_obstacles(self, depth_map: np.ndarray) -> List[Obstacle]:
        """Detect obstacles using depth information."""
        obstacles = []
        
        # Threshold for close objects (adjust based on depth sensor)
        close_threshold = 2.0  # meters
        
        # Create mask for close objects
        close_mask = depth_map < close_threshold
        
        # Find contours of close objects
        contours, _ = cv2.findContours(
            close_mask.astype(np.uint8), 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1000:  # Minimum area threshold
                x, y, w, h = cv2.boundingRect(contour)
                
                # Get average depth
                roi_depth = depth_map[y:y+h, x:x+w]
                avg_depth = np.mean(roi_depth[roi_depth > 0])
                
                obstacle = Obstacle(
                    center=(x + w//2, y + h//2),
                    width=w,
                    height=h,
                    distance=avg_depth,
                    confidence=min(area / 20000, 1.0),
                    obstacle_type="depth_detected"
                )
                obstacles.append(obstacle)
        
        return obstacles
    
    def _filter_obstacles(self, obstacles: List[Obstacle]) -> List[Obstacle]:
        """Filter and merge overlapping obstacle detections."""
        if not obstacles:
            return obstacles
        
        # Sort by confidence
        obstacles.sort(key=lambda x: x.confidence, reverse=True)
        
        filtered = []
        for obstacle in obstacles:
            # Check for overlap with existing obstacles
            overlap = False
            for existing in filtered:
                if self._calculate_overlap(obstacle, existing) > 0.3:
                    overlap = True
                    break
            
            if not overlap:
                filtered.append(obstacle)
        
        return filtered
    
    def _calculate_overlap(self, obs1: Obstacle, obs2: Obstacle) -> float:
        """Calculate overlap ratio between two obstacles."""
        x1, y1 = obs1.center
        w1, h1 = obs1.width, obs1.height
        x2, y2 = obs2.center
        w2, h2 = obs2.width, obs2.height
        
        # Calculate intersection
        x_left = max(x1 - w1//2, x2 - w2//2)
        y_top = max(y1 - h1//2, y2 - h2//2)
        x_right = min(x1 + w1//2, x2 + w2//2)
        y_bottom = min(y1 + h1//2, y2 + h2//2)
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        union = w1 * h1 + w2 * h2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _estimate_distance(self, width: int, height: int) -> float:
        """
        Estimate distance to obstacle based on size.
        This is a simplified estimation - in practice, you'd use
        stereo vision or depth sensors for accurate measurements.
        """
        # Simplified distance estimation based on object size
        # Larger objects appear closer
        size_factor = (width * height) ** 0.5
        estimated_distance = max(1.0, 50.0 / size_factor)
        return estimated_distance
    
    def _update_motion_history(self, frame: np.ndarray):
        """Update motion history for temporal analysis."""
        self.motion_history.append(frame.copy())
        if len(self.motion_history) > self.max_history:
            self.motion_history.pop(0)
    
    def get_safe_direction(self, obstacles: List[Obstacle], current_heading: float) -> float:
        """
        Calculate safe flight direction based on detected obstacles.
        
        Args:
            obstacles: List of detected obstacles
            current_heading: Current drone heading in degrees
            
        Returns:
            Recommended heading in degrees
        """
        if not obstacles:
            return current_heading
        
        # Create obstacle map
        obstacle_map = np.zeros(self.camera_resolution[::-1], dtype=np.float32)
        
        for obstacle in obstacles:
            x, y = obstacle.center
            w, h = obstacle.width, obstacle.height
            
            # Create obstacle influence area
            cv2.ellipse(obstacle_map, (x, y), (w//2, h//2), 0, 0, 360, 
                       obstacle.confidence * 10, -1)
        
        # Find safe direction using potential field
        safe_heading = self._calculate_potential_field_heading(
            obstacle_map, current_heading
        )
        
        return safe_heading
    
    def _calculate_potential_field_heading(self, obstacle_map: np.ndarray, 
                                         current_heading: float) -> float:
        """Calculate heading using potential field method."""
        height, width = obstacle_map.shape
        center_x, center_y = width // 2, height // 2
        
        # Calculate gradient
        grad_x = cv2.Sobel(obstacle_map, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(obstacle_map, cv2.CV_32F, 0, 1, ksize=3)
        
        # Get gradient at center
        gx = grad_y[center_y, center_x]
        gy = grad_x[center_y, center_x]
        
        if gx == 0 and gy == 0:
            return current_heading
        
        # Calculate angle
        angle = np.arctan2(gy, gx) * 180 / np.pi
        
        # Adjust for drone coordinate system
        safe_heading = (angle + 90) % 360
        
        return safe_heading
