"""
Navigation controller for obstacle avoidance and path planning.

This module implements the navigation logic that uses obstacle detection
results to make real-time flight decisions.
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
from loguru import logger

from .obstacle_detector import Obstacle, ObstacleDetector


class FlightMode(Enum):
    """Flight mode enumeration."""
    NORMAL = "normal"
    AVOIDANCE = "avoidance"
    EMERGENCY = "emergency"
    LANDING = "landing"


@dataclass
class FlightCommand:
    """Represents a flight command with velocity and heading."""
    linear_velocity: Tuple[float, float, float]  # x, y, z
    angular_velocity: Tuple[float, float, float]  # roll, pitch, yaw
    mode: FlightMode
    confidence: float


class NavigationController:
    """
    Advanced navigation controller for autonomous drone flight.
    
    Integrates obstacle detection with path planning to provide
    safe and efficient navigation commands.
    """
    
    def __init__(self, max_speed: float = 5.0, safety_distance: float = 2.0):
        """
        Initialize the navigation controller.
        
        Args:
            max_speed: Maximum flight speed in m/s
            safety_distance: Minimum safety distance from obstacles in meters
        """
        self.max_speed = max_speed
        self.safety_distance = safety_distance
        self.obstacle_detector = ObstacleDetector()
        
        # Navigation state
        self.current_position = np.array([0.0, 0.0, 0.0])
        self.current_heading = 0.0
        self.target_position = np.array([0.0, 0.0, 0.0])
        self.flight_mode = FlightMode.NORMAL
        
        # PID controllers for smooth navigation
        self._setup_pid_controllers()
        
        logger.info("Navigation controller initialized")
    
    def _setup_pid_controllers(self):
        """Initialize PID controllers for smooth navigation."""
        # Position PID (x, y, z)
        self.position_pid = {
            'x': {'kp': 1.0, 'ki': 0.1, 'kd': 0.05, 'integral': 0.0, 'prev_error': 0.0},
            'y': {'kp': 1.0, 'ki': 0.1, 'kd': 0.05, 'integral': 0.0, 'prev_error': 0.0},
            'z': {'kp': 1.0, 'ki': 0.1, 'kd': 0.05, 'integral': 0.0, 'prev_error': 0.0}
        }
        
        # Heading PID
        self.heading_pid = {'kp': 2.0, 'ki': 0.1, 'kd': 0.1, 'integral': 0.0, 'prev_error': 0.0}
    
    def update_state(self, position: np.ndarray, heading: float, 
                    obstacles: List[Obstacle], target: Optional[np.ndarray] = None):
        """
        Update navigation state and generate flight commands.
        
        Args:
            position: Current drone position (x, y, z)
            heading: Current heading in degrees
            obstacles: List of detected obstacles
            target: Target position (optional)
        """
        self.current_position = position
        self.current_heading = heading
        
        if target is not None:
            self.target_position = target
        
        # Determine flight mode based on obstacles
        self._update_flight_mode(obstacles)
        
        # Generate flight command
        command = self._generate_flight_command(obstacles)
        
        return command
    
    def _update_flight_mode(self, obstacles: List[Obstacle]):
        """Update flight mode based on obstacle analysis."""
        if not obstacles:
            self.flight_mode = FlightMode.NORMAL
            return
        
        # Check for emergency situations
        critical_obstacles = [obs for obs in obstacles 
                            if obs.distance < self.safety_distance and obs.confidence > 0.7]
        
        if critical_obstacles:
            self.flight_mode = FlightMode.EMERGENCY
        elif any(obs.distance < self.safety_distance * 1.5 for obs in obstacles):
            self.flight_mode = FlightMode.AVOIDANCE
        else:
            self.flight_mode = FlightMode.NORMAL
    
    def _generate_flight_command(self, obstacles: List[Obstacle]) -> FlightCommand:
        """Generate flight command based on current state and obstacles."""
        if self.flight_mode == FlightMode.EMERGENCY:
            return self._emergency_avoidance(obstacles)
        elif self.flight_mode == FlightMode.AVOIDANCE:
            return self._obstacle_avoidance(obstacles)
        else:
            return self._normal_navigation()
    
    def _emergency_avoidance(self, obstacles: List[Obstacle]) -> FlightCommand:
        """Emergency avoidance maneuver."""
        # Find the safest direction
        safe_heading = self.obstacle_detector.get_safe_direction(
            obstacles, self.current_heading
        )
        
        # Calculate heading error
        heading_error = self._normalize_angle(safe_heading - self.current_heading)
        
        # High angular velocity for quick turn
        angular_velocity = (0.0, 0.0, np.clip(heading_error * 0.1, -2.0, 2.0))
        
        # Reduce forward speed
        linear_velocity = (0.5, 0.0, 0.0)  # Slow forward movement
        
        return FlightCommand(
            linear_velocity=linear_velocity,
            angular_velocity=angular_velocity,
            mode=FlightMode.EMERGENCY,
            confidence=0.9
        )
    
    def _obstacle_avoidance(self, obstacles: List[Obstacle]) -> FlightCommand:
        """Standard obstacle avoidance maneuver."""
        # Calculate avoidance vector
        avoidance_vector = self._calculate_avoidance_vector(obstacles)
        
        # Combine with target seeking
        target_vector = self._calculate_target_vector()
        
        # Weighted combination
        combined_vector = 0.7 * avoidance_vector + 0.3 * target_vector
        
        # Convert to velocity commands
        linear_velocity = self._vector_to_velocity(combined_vector)
        angular_velocity = self._calculate_angular_velocity(combined_vector)
        
        return FlightCommand(
            linear_velocity=linear_velocity,
            angular_velocity=angular_velocity,
            mode=FlightMode.AVOIDANCE,
            confidence=0.8
        )
    
    def _normal_navigation(self) -> FlightCommand:
        """Normal navigation toward target."""
        # Calculate target vector
        target_vector = self._calculate_target_vector()
        
        # Convert to velocity commands
        linear_velocity = self._vector_to_velocity(target_vector)
        angular_velocity = self._calculate_angular_velocity(target_vector)
        
        return FlightCommand(
            linear_velocity=linear_velocity,
            angular_velocity=angular_velocity,
            mode=FlightMode.NORMAL,
            confidence=1.0
        )
    
    def _calculate_avoidance_vector(self, obstacles: List[Obstacle]) -> np.ndarray:
        """Calculate avoidance vector from obstacles."""
        avoidance_vector = np.zeros(3)
        
        for obstacle in obstacles:
            # Calculate repulsion force
            obstacle_pos = self._obstacle_to_3d_position(obstacle)
            direction = self.current_position - obstacle_pos
            distance = np.linalg.norm(direction)
            
            if distance > 0:
                # Normalize direction
                direction = direction / distance
                
                # Calculate repulsion strength
                strength = obstacle.confidence * (1.0 / (distance + 0.1))
                
                # Add to avoidance vector
                avoidance_vector += strength * direction
        
        return avoidance_vector
    
    def _calculate_target_vector(self) -> np.ndarray:
        """Calculate vector toward target."""
        target_vector = self.target_position - self.current_position
        distance = np.linalg.norm(target_vector)
        
        if distance > 0:
            target_vector = target_vector / distance
        
        return target_vector
    
    def _obstacle_to_3d_position(self, obstacle: Obstacle) -> np.ndarray:
        """Convert 2D obstacle position to 3D world position."""
        # Simplified conversion - in practice, you'd use camera calibration
        # and depth information for accurate 3D positioning
        
        # Convert image coordinates to world coordinates
        x_offset = (obstacle.center[0] - 320) / 320 * obstacle.distance
        y_offset = (obstacle.center[1] - 240) / 240 * obstacle.distance
        
        # Calculate 3D position relative to drone
        obstacle_3d = np.array([
            self.current_position[0] + x_offset,
            self.current_position[1] + y_offset,
            self.current_position[2] - obstacle.distance
        ])
        
        return obstacle_3d
    
    def _vector_to_velocity(self, vector: np.ndarray) -> Tuple[float, float, float]:
        """Convert 3D vector to linear velocity commands."""
        # Scale by max speed
        velocity = vector * self.max_speed
        
        # Limit to max speed
        speed = np.linalg.norm(velocity)
        if speed > self.max_speed:
            velocity = velocity / speed * self.max_speed
        
        return tuple(velocity)
    
    def _calculate_angular_velocity(self, target_vector: np.ndarray) -> Tuple[float, float, float]:
        """Calculate angular velocity to align with target direction."""
        # Calculate desired heading
        desired_heading = np.arctan2(target_vector[1], target_vector[0]) * 180 / np.pi
        
        # Calculate heading error
        heading_error = self._normalize_angle(desired_heading - self.current_heading)
        
        # PID control for heading
        yaw_rate = self._pid_control(self.heading_pid, heading_error)
        
        return (0.0, 0.0, yaw_rate)
    
    def _pid_control(self, pid_params: dict, error: float) -> float:
        """Simple PID controller implementation."""
        # Proportional term
        p_term = pid_params['kp'] * error
        
        # Integral term
        pid_params['integral'] += error
        i_term = pid_params['ki'] * pid_params['integral']
        
        # Derivative term
        d_term = pid_params['kd'] * (error - pid_params['prev_error'])
        pid_params['prev_error'] = error
        
        # Calculate output
        output = p_term + i_term + d_term
        
        return np.clip(output, -2.0, 2.0)
    
    def _normalize_angle(self, angle: float) -> float:
        """Normalize angle to [-180, 180] range."""
        while angle > 180:
            angle -= 360
        while angle < -180:
            angle += 360
        return angle
    
    def set_target(self, target_position: np.ndarray):
        """Set navigation target."""
        self.target_position = target_position
        logger.info(f"Target set to: {target_position}")
    
    def get_navigation_status(self) -> dict:
        """Get current navigation status."""
        return {
            'position': self.current_position.tolist(),
            'heading': self.current_heading,
            'target': self.target_position.tolist(),
            'mode': self.flight_mode.value,
            'distance_to_target': np.linalg.norm(self.target_position - self.current_position)
        }
