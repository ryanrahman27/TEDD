"""
Main simulation runner for TEDD system.

This script provides a comprehensive simulation environment that
integrates all TEDD components for testing and validation.
"""

import rclpy
from rclpy.node import Node
import numpy as np
import time
import threading
from typing import Dict, List, Any, Optional
from loguru import logger

from gazebo_simulator import TEDDGazeboSimulator
from ..obstacle_avoidance.obstacle_detector import ObstacleDetector
from ..obstacle_avoidance.navigation_controller import NavigationController
from ..reinforcement_learning.drone_agent import DroneAgent


class TEDDSimulationRunner(Node):
    """
    Comprehensive simulation runner for TEDD system.
    
    Integrates all components including obstacle avoidance,
    reinforcement learning, and navigation systems.
    """
    
    def __init__(self, node_name: str = 'tedd_simulation_runner'):
        """
        Initialize the simulation runner.
        
        Args:
            node_name: Name of the ROS2 node
        """
        super().__init__(node_name)
        
        # Initialize components
        self.gazebo_simulator = TEDDGazeboSimulator()
        self.obstacle_detector = ObstacleDetector()
        self.navigation_controller = NavigationController()
        self.rl_agent = None  # Will be loaded if available
        
        # Simulation state
        self.simulation_running = False
        self.current_mission = None
        self.performance_metrics = {}
        
        # Setup ROS2 communication
        self._setup_ros2_communication()
        
        # Start simulation
        self.simulation_timer = self.create_timer(0.1, self._simulation_loop)
        
        logger.info("TEDD Simulation Runner initialized")
    
    def _setup_ros2_communication(self):
        """Setup ROS2 communication for simulation."""
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from geometry_msgs.msg import Twist, PoseStamped
        from std_msgs.msg import String
        
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # Publishers
        self.cmd_vel_publisher = self.create_publisher(Twist, '/tedd/cmd_vel', qos_profile)
        self.target_publisher = self.create_publisher(PoseStamped, '/tedd/target', qos_profile)
        self.mission_publisher = self.create_publisher(String, '/tedd/mission', qos_profile)
        
        # Subscribers
        self.pose_subscriber = self.create_subscription(
            PoseStamped, '/tedd/pose', self._pose_callback, qos_profile
        )
        self.camera_subscriber = self.create_subscription(
            Image, '/tedd/camera/image_raw', self._camera_callback, qos_profile
        )
        self.lidar_subscriber = self.create_subscription(
            LaserScan, '/tedd/lidar/scan', self._lidar_callback, qos_profile
        )
    
    def _simulation_loop(self):
        """Main simulation loop."""
        if not self.simulation_running:
            return
        
        # Get current drone state
        drone_state = self.gazebo_simulator.get_simulation_state()
        
        # Process camera data for obstacle detection
        if hasattr(self, 'current_camera_data'):
            obstacles = self.obstacle_detector.detect_obstacles(self.current_camera_data)
        else:
            obstacles = []
        
        # Update navigation controller
        current_position = np.array(drone_state['drone_pose'][:3])
        current_heading = drone_state['drone_pose'][5]  # yaw
        
        # Generate navigation command
        command = self.navigation_controller.update_state(
            current_position, current_heading, obstacles
        )
        
        # Apply RL agent if available
        if self.rl_agent:
            observation = self._create_observation(drone_state, obstacles)
            rl_action, _ = self.rl_agent.predict(observation)
            # Combine RL action with navigation command
            command = self._combine_commands(command, rl_action)
        
        # Send command to simulator
        self._send_velocity_command(command)
        
        # Update performance metrics
        self._update_performance_metrics(drone_state, obstacles)
    
    def _create_observation(self, drone_state: Dict[str, Any], obstacles: List) -> np.ndarray:
        """Create observation vector for RL agent."""
        # Combine drone state and obstacle information
        drone_pose = np.array(drone_state['drone_pose'])
        target_pose = np.array(drone_state['target_pose'])
        
        # Create obstacle vector (simplified)
        obstacle_vector = np.zeros(10)  # Max 10 obstacles
        for i, obstacle in enumerate(obstacles[:10]):
            obstacle_vector[i] = obstacle.distance
        
        # Combine all information
        observation = np.concatenate([
            drone_pose,
            target_pose,
            obstacle_vector
        ])
        
        return observation.astype(np.float32)
    
    def _combine_commands(self, nav_command, rl_action: np.ndarray):
        """Combine navigation and RL commands."""
        # Weight the commands (70% navigation, 30% RL)
        combined_linear = (
            0.7 * np.array(nav_command.linear_velocity) +
            0.3 * rl_action[:3]
        )
        combined_angular = (
            0.7 * np.array(nav_command.angular_velocity) +
            0.3 * rl_action[3:]
        )
        
        # Create new command
        from dataclasses import dataclass
        from ..obstacle_avoidance.navigation_controller import FlightCommand, FlightMode
        
        return FlightCommand(
            linear_velocity=tuple(combined_linear),
            angular_velocity=tuple(combined_angular),
            mode=nav_command.mode,
            confidence=nav_command.confidence * 0.8  # Slightly reduce confidence
        )
    
    def _send_velocity_command(self, command):
        """Send velocity command to simulator."""
        from geometry_msgs.msg import Twist
        
        twist_msg = Twist()
        twist_msg.linear.x = command.linear_velocity[0]
        twist_msg.linear.y = command.linear_velocity[1]
        twist_msg.linear.z = command.linear_velocity[2]
        twist_msg.angular.x = command.angular_velocity[0]
        twist_msg.angular.y = command.angular_velocity[1]
        twist_msg.angular.z = command.angular_velocity[2]
        
        self.cmd_vel_publisher.publish(twist_msg)
    
    def _pose_callback(self, msg):
        """Handle pose updates."""
        # Update navigation controller with current pose
        pass
    
    def _camera_callback(self, msg):
        """Handle camera data."""
        # Convert ROS image to OpenCV format
        import cv2
        from cv_bridge import CvBridge
        
        bridge = CvBridge()
        try:
            self.current_camera_data = bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            logger.warning(f"Failed to convert camera image: {e}")
    
    def _lidar_callback(self, msg):
        """Handle LiDAR data."""
        # Process LiDAR data for obstacle detection
        ranges = np.array(msg.ranges)
        angles = np.linspace(msg.angle_min, msg.angle_max, len(ranges))
        
        # Find obstacles in LiDAR data
        obstacle_ranges = ranges[ranges < msg.range_max]
        obstacle_angles = angles[ranges < msg.range_max]
        
        # Convert to cartesian coordinates
        obstacle_x = obstacle_ranges * np.cos(obstacle_angles)
        obstacle_y = obstacle_ranges * np.sin(obstacle_angles)
        
        # Update obstacle information
        self.current_lidar_obstacles = list(zip(obstacle_x, obstacle_y))
    
    def _update_performance_metrics(self, drone_state: Dict[str, Any], obstacles: List):
        """Update performance metrics."""
        current_time = time.time()
        
        if not hasattr(self, 'start_time'):
            self.start_time = current_time
        
        # Calculate metrics
        distance_to_target = np.linalg.norm(
            np.array(drone_state['target_pose'][:3]) - 
            np.array(drone_state['drone_pose'][:3])
        )
        
        # Update performance dictionary
        self.performance_metrics.update({
            'simulation_time': current_time - self.start_time,
            'distance_to_target': distance_to_target,
            'obstacles_detected': len(obstacles),
            'mission_progress': drone_state['current_waypoint'],
            'flight_mode': self.navigation_controller.flight_mode.value
        })
    
    def load_rl_agent(self, model_path: str, algorithm: str = 'PPO'):
        """Load a trained RL agent."""
        try:
            self.rl_agent = DroneAgent(algorithm=algorithm)
            self.rl_agent.load_model(model_path)
            logger.info(f"RL agent loaded from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load RL agent: {e}")
    
    def start_mission(self, waypoints: List[np.ndarray]):
        """Start a new mission."""
        self.current_mission = waypoints
        self.gazebo_simulator.set_mission_waypoints(waypoints)
        self.simulation_running = True
        logger.info(f"Mission started with {len(waypoints)} waypoints")
    
    def stop_simulation(self):
        """Stop the simulation."""
        self.simulation_running = False
        logger.info("Simulation stopped")
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Get performance report."""
        return {
            'performance_metrics': self.performance_metrics,
            'simulation_state': self.gazebo_simulator.get_simulation_state(),
            'navigation_status': self.navigation_controller.get_navigation_status()
        }


def create_test_scenario() -> TEDDSimulationRunner:
    """Create a test scenario for simulation."""
    runner = TEDDSimulationRunner()
    
    # Add obstacles to simulation
    runner.gazebo_simulator.add_static_obstacle(np.array([5.0, 3.0, 2.0]), 1.5)
    runner.gazebo_simulator.add_static_obstacle(np.array([8.0, -2.0, 3.0]), 2.0)
    runner.gazebo_simulator.add_dynamic_obstacle(
        np.array([3.0, 0.0, 1.5]), 1.0, np.array([0.5, 0.0, 0.0])
    )
    
    # Set mission waypoints
    waypoints = [
        np.array([5.0, 0.0, 2.0]),
        np.array([10.0, 5.0, 3.0]),
        np.array([15.0, 0.0, 2.0])
    ]
    
    return runner, waypoints


def main():
    """Main simulation function."""
    rclpy.init()
    
    try:
        # Create simulation runner
        runner, waypoints = create_test_scenario()
        
        # Optionally load RL agent
        # runner.load_rl_agent("models/drone_agent_ppo", "PPO")
        
        # Start mission
        runner.start_mission(waypoints)
        
        logger.info("Starting TEDD simulation...")
        logger.info("Press Ctrl+C to stop")
        
        # Run simulation
        rclpy.spin(runner)
        
    except KeyboardInterrupt:
        logger.info("Simulation stopped by user")
    except Exception as e:
        logger.error(f"Simulation error: {e}")
    finally:
        if 'runner' in locals():
            runner.stop_simulation()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
