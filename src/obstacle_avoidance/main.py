"""
Main obstacle avoidance system for TEDD drone.

This script demonstrates the real-time obstacle avoidance capabilities
using OpenCV for computer vision processing.
"""

import cv2
import numpy as np
import time
from typing import Optional
from loguru import logger

from obstacle_detector import ObstacleDetector
from navigation_controller import NavigationController


class TEDDObstacleAvoidance:
    """
    Main class for TEDD obstacle avoidance system.
    
    Integrates computer vision, obstacle detection, and navigation
    control for autonomous drone operation.
    """
    
    def __init__(self, camera_index: int = 0):
        """
        Initialize the obstacle avoidance system.
        
        Args:
            camera_index: Camera device index
        """
        self.camera_index = camera_index
        self.cap = None
        self.obstacle_detector = ObstacleDetector()
        self.navigation_controller = NavigationController()
        
        # System state
        self.running = False
        self.frame_count = 0
        self.fps = 0
        self.last_time = time.time()
        
        logger.info("TEDD Obstacle Avoidance System initialized")
    
    def initialize_camera(self) -> bool:
        """Initialize camera capture."""
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                logger.error(f"Failed to open camera {self.camera_index}")
                return False
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            logger.info("Camera initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Camera initialization failed: {e}")
            return False
    
    def run(self):
        """Main execution loop for obstacle avoidance."""
        if not self.initialize_camera():
            return
        
        self.running = True
        logger.info("Starting obstacle avoidance system...")
        
        try:
            while self.running:
                # Capture frame
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning("Failed to capture frame")
                    continue
                
                # Process frame
                self._process_frame(frame)
                
                # Calculate FPS
                self._update_fps()
                
                # Check for exit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            logger.info("System interrupted by user")
        except Exception as e:
            logger.error(f"System error: {e}")
        finally:
            self.cleanup()
    
    def _process_frame(self, frame: np.ndarray):
        """Process a single frame for obstacle detection and navigation."""
        # Detect obstacles
        obstacles = self.obstacle_detector.detect_obstacles(frame)
        
        # Update navigation
        current_position = np.array([0.0, 0.0, 0.0])  # Simulated position
        current_heading = 0.0  # Simulated heading
        
        command = self.navigation_controller.update_state(
            current_position, current_heading, obstacles
        )
        
        # Visualize results
        self._visualize_results(frame, obstacles, command)
        
        # Log important events
        if obstacles:
            logger.info(f"Detected {len(obstacles)} obstacles")
            for i, obstacle in enumerate(obstacles):
                logger.debug(f"Obstacle {i}: {obstacle.obstacle_type}, "
                           f"distance: {obstacle.distance:.2f}m, "
                           f"confidence: {obstacle.confidence:.2f}")
    
    def _visualize_results(self, frame: np.ndarray, obstacles: list, command):
        """Visualize detection results and navigation commands."""
        # Draw obstacles
        for obstacle in obstacles:
            x, y = obstacle.center
            w, h = obstacle.width, obstacle.height
            
            # Color based on distance
            if obstacle.distance < 2.0:
                color = (0, 0, 255)  # Red for close obstacles
            elif obstacle.distance < 5.0:
                color = (0, 255, 255)  # Yellow for medium distance
            else:
                color = (0, 255, 0)  # Green for far obstacles
            
            # Draw bounding box
            cv2.rectangle(frame, 
                         (x - w//2, y - h//2), 
                         (x + w//2, y + h//2), 
                         color, 2)
            
            # Draw distance text
            cv2.putText(frame, f"{obstacle.distance:.1f}m", 
                       (x - w//2, y - h//2 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Draw confidence
            cv2.putText(frame, f"{obstacle.confidence:.2f}", 
                       (x - w//2, y + h//2 + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Draw navigation information
        self._draw_navigation_info(frame, command)
        
        # Draw FPS
        cv2.putText(frame, f"FPS: {self.fps:.1f}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show frame
        cv2.imshow('TEDD Obstacle Avoidance', frame)
    
    def _draw_navigation_info(self, frame: np.ndarray, command):
        """Draw navigation information on frame."""
        # Draw flight mode
        mode_text = f"Mode: {command.mode.value.upper()}"
        cv2.putText(frame, mode_text, (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw velocity commands
        vel_text = f"Vel: ({command.linear_velocity[0]:.2f}, {command.linear_velocity[1]:.2f}, {command.linear_velocity[2]:.2f})"
        cv2.putText(frame, vel_text, (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw angular velocity
        ang_vel_text = f"AngVel: ({command.angular_velocity[0]:.2f}, {command.angular_velocity[1]:.2f}, {command.angular_velocity[2]:.2f})"
        cv2.putText(frame, ang_vel_text, (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw confidence
        conf_text = f"Confidence: {command.confidence:.2f}"
        cv2.putText(frame, conf_text, (10, 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def _update_fps(self):
        """Update FPS calculation."""
        self.frame_count += 1
        current_time = time.time()
        
        if current_time - self.last_time >= 1.0:
            self.fps = self.frame_count / (current_time - self.last_time)
            self.frame_count = 0
            self.last_time = current_time
    
    def set_target(self, target_position: np.ndarray):
        """Set navigation target."""
        self.navigation_controller.set_target(target_position)
        logger.info(f"Navigation target set to: {target_position}")
    
    def stop(self):
        """Stop the obstacle avoidance system."""
        self.running = False
        logger.info("Stopping obstacle avoidance system...")
    
    def cleanup(self):
        """Clean up resources."""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        logger.info("System cleanup completed")


def main():
    """Main function to run the obstacle avoidance system."""
    # Configure logging
    logger.add("logs/obstacle_avoidance.log", rotation="1 day", retention="7 days")
    
    # Create and run system
    system = TEDDObstacleAvoidance()
    
    # Set a sample target (in practice, this would come from mission planning)
    target = np.array([10.0, 5.0, 2.0])  # 10m forward, 5m right, 2m up
    system.set_target(target)
    
    # Run the system
    system.run()


if __name__ == "__main__":
    main()
