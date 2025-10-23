"""
Custom OpenAI Gym environment for drone navigation and obstacle avoidance.

This environment simulates a drone's flight dynamics and provides
a realistic training environment for reinforcement learning algorithms.
"""

import gym
import numpy as np
from gym import spaces
from typing import Tuple, Dict, Any, Optional
import math
from loguru import logger


class DroneNavigationEnv(gym.Env):
    """
    Custom Gym environment for drone navigation training.
    
    The environment simulates a drone navigating through a 3D space
    with obstacles, wind conditions, and various mission objectives.
    """
    
    metadata = {'render.modes': ['human', 'rgb_array']}
    
    def __init__(self, 
                 world_size: Tuple[float, float, float] = (100.0, 100.0, 50.0),
                 max_speed: float = 10.0,
                 max_angular_velocity: float = 2.0,
                 obstacle_density: float = 0.1,
                 wind_enabled: bool = True):
        """
        Initialize the drone navigation environment.
        
        Args:
            world_size: Size of the 3D world (x, y, z) in meters
            max_speed: Maximum drone speed in m/s
            max_angular_velocity: Maximum angular velocity in rad/s
            obstacle_density: Density of obstacles (0.0 to 1.0)
            wind_enabled: Whether to include wind effects
        """
        super().__init__()
        
        self.world_size = world_size
        self.max_speed = max_speed
        self.max_angular_velocity = max_angular_velocity
        self.obstacle_density = obstacle_density
        self.wind_enabled = wind_enabled
        
        # State space: [x, y, z, vx, vy, vz, roll, pitch, yaw, target_x, target_y, target_z]
        self.observation_space = spaces.Box(
            low=np.array([-world_size[0], -world_size[1], 0, -max_speed, -max_speed, -max_speed,
                         -math.pi, -math.pi, -math.pi, -world_size[0], -world_size[1], 0]),
            high=np.array([world_size[0], world_size[1], world_size[2], max_speed, max_speed, max_speed,
                          math.pi, math.pi, math.pi, world_size[0], world_size[1], world_size[2]]),
            dtype=np.float32
        )
        
        # Action space: [thrust_x, thrust_y, thrust_z, angular_velocity_x, angular_velocity_y, angular_velocity_z]
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0, -max_angular_velocity, -max_angular_velocity, -max_angular_velocity]),
            high=np.array([1.0, 1.0, 1.0, max_angular_velocity, max_angular_velocity, max_angular_velocity]),
            dtype=np.float32
        )
        
        # Environment state
        self.drone_state = None
        self.target_position = None
        self.obstacles = []
        self.wind_velocity = np.array([0.0, 0.0, 0.0])
        self.step_count = 0
        self.max_steps = 1000
        
        # Performance metrics
        self.total_reward = 0.0
        self.collision_count = 0
        self.success_count = 0
        
        logger.info("Drone navigation environment initialized")
    
    def reset(self) -> np.ndarray:
        """Reset the environment to initial state."""
        # Initialize drone state: [position, velocity, orientation]
        self.drone_state = {
            'position': np.array([0.0, 0.0, 10.0]),  # Start at 10m altitude
            'velocity': np.array([0.0, 0.0, 0.0]),
            'orientation': np.array([0.0, 0.0, 0.0])  # roll, pitch, yaw
        }
        
        # Set random target position
        self.target_position = self._generate_target_position()
        
        # Generate obstacles
        self.obstacles = self._generate_obstacles()
        
        # Initialize wind
        if self.wind_enabled:
            self.wind_velocity = self._generate_wind()
        
        # Reset counters
        self.step_count = 0
        self.total_reward = 0.0
        
        logger.info(f"Environment reset. Target: {self.target_position}")
        return self._get_observation()
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action vector from the agent
            
        Returns:
            observation, reward, done, info
        """
        self.step_count += 1
        
        # Apply action to drone
        self._apply_action(action)
        
        # Update drone physics
        self._update_physics()
        
        # Check for collisions
        collision = self._check_collisions()
        
        # Calculate reward
        reward = self._calculate_reward(collision)
        self.total_reward += reward
        
        # Check if episode is done
        done = self._is_done(collision)
        
        # Get observation
        observation = self._get_observation()
        
        # Create info dictionary
        info = {
            'collision': collision,
            'distance_to_target': np.linalg.norm(self.target_position - self.drone_state['position']),
            'total_reward': self.total_reward,
            'step_count': self.step_count
        }
        
        return observation, reward, done, info
    
    def _apply_action(self, action: np.ndarray):
        """Apply action to drone state."""
        # Clamp action values
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        # Extract thrust and angular velocity
        thrust = action[:3] * self.max_speed
        angular_velocity = action[3:]
        
        # Apply thrust to velocity (simplified dynamics)
        self.drone_state['velocity'] += thrust * 0.1  # dt = 0.1
        
        # Apply angular velocity to orientation
        self.drone_state['orientation'] += angular_velocity * 0.1
        
        # Normalize orientation angles
        self.drone_state['orientation'] = self._normalize_angles(self.drone_state['orientation'])
    
    def _update_physics(self):
        """Update drone physics simulation."""
        # Apply wind effects
        if self.wind_enabled:
            wind_force = self.wind_velocity * 0.1
            self.drone_state['velocity'] += wind_force
        
        # Apply gravity
        self.drone_state['velocity'][2] -= 9.81 * 0.1  # gravity in z direction
        
        # Update position
        self.drone_state['position'] += self.drone_state['velocity'] * 0.1
        
        # Apply drag (simplified)
        drag_coefficient = 0.1
        self.drone_state['velocity'] *= (1 - drag_coefficient)
        
        # Keep drone within world bounds
        self.drone_state['position'] = np.clip(
            self.drone_state['position'],
            [-self.world_size[0], -self.world_size[1], 0],
            self.world_size
        )
    
    def _check_collisions(self) -> bool:
        """Check for collisions with obstacles and boundaries."""
        pos = self.drone_state['position']
        
        # Check world boundaries
        if (pos[0] <= -self.world_size[0] or pos[0] >= self.world_size[0] or
            pos[1] <= -self.world_size[1] or pos[1] >= self.world_size[1] or
            pos[2] <= 0 or pos[2] >= self.world_size[2]):
            return True
        
        # Check obstacle collisions
        for obstacle in self.obstacles:
            distance = np.linalg.norm(pos - obstacle['position'])
            if distance < obstacle['radius']:
                return True
        
        return False
    
    def _calculate_reward(self, collision: bool) -> float:
        """Calculate reward for current state."""
        reward = 0.0
        
        if collision:
            reward = -100.0  # Large penalty for collision
            self.collision_count += 1
        else:
            # Distance-based reward
            distance_to_target = np.linalg.norm(self.target_position - self.drone_state['position'])
            max_distance = np.linalg.norm(self.world_size)
            distance_reward = (max_distance - distance_to_target) / max_distance * 10.0
            reward += distance_reward
            
            # Speed bonus (encourage efficient navigation)
            speed = np.linalg.norm(self.drone_state['velocity'])
            if speed > 0.1:  # Only reward if moving
                reward += speed * 0.1
            
            # Target reached bonus
            if distance_to_target < 2.0:  # Within 2 meters of target
                reward += 50.0
                self.success_count += 1
        
        # Efficiency penalty (encourage shorter paths)
        reward -= 0.01
        
        return reward
    
    def _is_done(self, collision: bool) -> bool:
        """Check if episode is done."""
        if collision:
            return True
        
        if self.step_count >= self.max_steps:
            return True
        
        # Check if target reached
        distance_to_target = np.linalg.norm(self.target_position - self.drone_state['position'])
        if distance_to_target < 1.0:  # Within 1 meter of target
            return True
        
        return False
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        pos = self.drone_state['position']
        vel = self.drone_state['velocity']
        ori = self.drone_state['orientation']
        target = self.target_position
        
        return np.concatenate([pos, vel, ori, target]).astype(np.float32)
    
    def _generate_target_position(self) -> np.ndarray:
        """Generate random target position."""
        target = np.array([
            np.random.uniform(-self.world_size[0] * 0.8, self.world_size[0] * 0.8),
            np.random.uniform(-self.world_size[1] * 0.8, self.world_size[1] * 0.8),
            np.random.uniform(5.0, self.world_size[2] * 0.8)
        ])
        return target
    
    def _generate_obstacles(self) -> list:
        """Generate random obstacles."""
        obstacles = []
        num_obstacles = int(self.obstacle_density * 50)  # Scale with world size
        
        for _ in range(num_obstacles):
            obstacle = {
                'position': np.array([
                    np.random.uniform(-self.world_size[0] * 0.9, self.world_size[0] * 0.9),
                    np.random.uniform(-self.world_size[1] * 0.9, self.world_size[1] * 0.9),
                    np.random.uniform(2.0, self.world_size[2] * 0.9)
                ]),
                'radius': np.random.uniform(1.0, 5.0)
            }
            obstacles.append(obstacle)
        
        return obstacles
    
    def _generate_wind(self) -> np.ndarray:
        """Generate random wind velocity."""
        wind_strength = np.random.uniform(0.0, 5.0)  # 0-5 m/s
        wind_direction = np.random.uniform(0, 2 * np.pi)
        
        wind_x = wind_strength * np.cos(wind_direction)
        wind_y = wind_strength * np.sin(wind_direction)
        wind_z = np.random.uniform(-1.0, 1.0)  # Vertical wind component
        
        return np.array([wind_x, wind_y, wind_z])
    
    def _normalize_angles(self, angles: np.ndarray) -> np.ndarray:
        """Normalize angles to [-π, π] range."""
        normalized = np.copy(angles)
        for i in range(len(angles)):
            while normalized[i] > np.pi:
                normalized[i] -= 2 * np.pi
            while normalized[i] < -np.pi:
                normalized[i] += 2 * np.pi
        return normalized
    
    def render(self, mode: str = 'human'):
        """Render the environment."""
        if mode == 'human':
            # Simple text-based rendering
            pos = self.drone_state['position']
            target = self.target_position
            distance = np.linalg.norm(target - pos)
            
            print(f"Step: {self.step_count}")
            print(f"Position: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})")
            print(f"Target: ({target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f})")
            print(f"Distance: {distance:.2f}m")
            print(f"Reward: {self.total_reward:.2f}")
            print("-" * 40)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get environment statistics."""
        return {
            'collision_count': self.collision_count,
            'success_count': self.success_count,
            'total_reward': self.total_reward,
            'step_count': self.step_count
        }
