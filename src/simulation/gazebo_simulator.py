"""
Gazebo simulation environment for TEDD drone system.

This module provides comprehensive simulation capabilities using
ROS2 and Gazebo for testing drone dynamics, obstacle scenarios,
and mission planning.
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import threading
import time
from loguru import logger

# ROS2 message types
from geometry_msgs.msg import Twist, PoseStamped, Vector3
from sensor_msgs.msg import Image, LaserScan, Imu
from nav_msgs.msg import Odometry
from std_msgs.msg import String, Float32
from tf2_ros import TransformBroadcaster
from geometry_msgs.msg import TransformStamped


class TEDDGazeboSimulator(Node):
    """
    Comprehensive Gazebo simulation environment for TEDD drone.
    
    Provides realistic physics simulation, sensor data, and
    mission scenario testing capabilities.
    """
    
    def __init__(self, node_name: str = 'tedd_gazebo_simulator'):
        """
        Initialize the Gazebo simulator.
        
        Args:
            node_name: Name of the ROS2 node
        """
        super().__init__(node_name)
        
        # Simulation state
        self.drone_pose = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # x, y, z, roll, pitch, yaw
        self.drone_velocity = np.array([0.0, 0.0, 0.0])
        self.drone_angular_velocity = np.array([0.0, 0.0, 0.0])
        self.target_pose = np.array([10.0, 5.0, 2.0, 0.0, 0.0, 0.0])
        
        # Simulation parameters
        self.dt = 0.01  # Simulation timestep
        self.gravity = 9.81
        self.mass = 1.0  # Drone mass in kg
        self.inertia = np.array([0.1, 0.1, 0.2])  # Moment of inertia
        
        # Obstacles in simulation
        self.obstacles = []
        self.dynamic_obstacles = []
        
        # Mission state
        self.mission_active = False
        self.mission_waypoints = []
        self.current_waypoint_index = 0
        
        # Setup ROS2 communication
        self._setup_ros2_communication()
        
        # Start simulation loop
        self.simulation_timer = self.create_timer(self.dt, self._simulation_loop)
        
        logger.info("TEDD Gazebo Simulator initialized")
    
    def _setup_ros2_communication(self):
        """Setup ROS2 publishers and subscribers."""
        # QoS profile for reliable communication
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # Publishers
        self.pose_publisher = self.create_publisher(PoseStamped, '/tedd/pose', qos_profile)
        self.odometry_publisher = self.create_publisher(Odometry, '/tedd/odometry', qos_profile)
        self.imu_publisher = self.create_publisher(Imu, '/tedd/imu', qos_profile)
        self.camera_publisher = self.create_publisher(Image, '/tedd/camera/image_raw', qos_profile)
        self.lidar_publisher = self.create_publisher(LaserScan, '/tedd/lidar/scan', qos_profile)
        self.status_publisher = self.create_publisher(String, '/tedd/status', qos_profile)
        
        # Subscribers
        self.cmd_vel_subscriber = self.create_subscription(
            Twist, '/tedd/cmd_vel', self._cmd_vel_callback, qos_profile
        )
        self.target_subscriber = self.create_subscription(
            PoseStamped, '/tedd/target', self._target_callback, qos_profile
        )
        self.mission_subscriber = self.create_subscription(
            String, '/tedd/mission', self._mission_callback, qos_profile
        )
        
        # Transform broadcaster
        self.tf_broadcaster = TransformBroadcaster(self)
        
        logger.info("ROS2 communication setup completed")
    
    def _simulation_loop(self):
        """Main simulation loop."""
        # Update drone physics
        self._update_drone_physics()
        
        # Update dynamic obstacles
        self._update_dynamic_obstacles()
        
        # Publish sensor data
        self._publish_sensor_data()
        
        # Publish pose and odometry
        self._publish_pose_data()
        
        # Update mission progress
        self._update_mission_progress()
    
    def _update_drone_physics(self):
        """Update drone physics simulation."""
        # Get current command
        cmd_vel = getattr(self, 'current_cmd_vel', np.zeros(6))
        
        # Apply forces and torques
        forces = cmd_vel[:3] * self.mass
        torques = cmd_vel[3:] * self.inertia
        
        # Update velocity
        self.drone_velocity += forces / self.mass * self.dt
        self.drone_angular_velocity += torques / self.inertia * self.dt
        
        # Apply gravity
        self.drone_velocity[2] -= self.gravity * self.dt
        
        # Update position
        self.drone_pose[:3] += self.drone_velocity * self.dt
        self.drone_pose[3:] += self.drone_angular_velocity * self.dt
        
        # Normalize angles
        self.drone_pose[3:] = self._normalize_angles(self.drone_pose[3:])
        
        # Apply drag
        drag_coefficient = 0.1
        self.drone_velocity *= (1 - drag_coefficient * self.dt)
        self.drone_angular_velocity *= (1 - drag_coefficient * self.dt)
    
    def _update_dynamic_obstacles(self):
        """Update dynamic obstacles in simulation."""
        for obstacle in self.dynamic_obstacles:
            # Simple movement pattern for dynamic obstacles
            obstacle['position'] += obstacle['velocity'] * self.dt
            
            # Bounce off boundaries
            if obstacle['position'][0] < -50 or obstacle['position'][0] > 50:
                obstacle['velocity'][0] *= -1
            if obstacle['position'][1] < -50 or obstacle['position'][1] > 50:
                obstacle['velocity'][1] *= -1
    
    def _publish_sensor_data(self):
        """Publish simulated sensor data."""
        # Publish IMU data
        self._publish_imu_data()
        
        # Publish camera data
        self._publish_camera_data()
        
        # Publish LiDAR data
        self._publish_lidar_data()
    
    def _publish_imu_data(self):
        """Publish IMU sensor data."""
        imu_msg = Imu()
        imu_msg.header.stamp = self.get_clock().now().to_msg()
        imu_msg.header.frame_id = 'tedd_base_link'
        
        # Linear acceleration (including gravity)
        imu_msg.linear_acceleration.x = 0.0
        imu_msg.linear_acceleration.y = 0.0
        imu_msg.linear_acceleration.z = -self.gravity
        
        # Angular velocity
        imu_msg.angular_velocity.x = self.drone_angular_velocity[0]
        imu_msg.angular_velocity.y = self.drone_angular_velocity[1]
        imu_msg.angular_velocity.z = self.drone_angular_velocity[2]
        
        # Orientation (quaternion)
        roll, pitch, yaw = self.drone_pose[3:]
        imu_msg.orientation = self._euler_to_quaternion(roll, pitch, yaw)
        
        self.imu_publisher.publish(imu_msg)
    
    def _publish_camera_data(self):
        """Publish camera image data."""
        # Create a simple image for demonstration
        # In practice, this would render the 3D scene
        image_msg = Image()
        image_msg.header.stamp = self.get_clock().now().to_msg()
        image_msg.header.frame_id = 'tedd_camera'
        image_msg.height = 480
        image_msg.width = 640
        image_msg.encoding = 'rgb8'
        image_msg.step = 640 * 3
        
        # Create a simple pattern (in practice, render 3D scene)
        image_data = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Add some visual elements based on drone state
        center_x, center_y = 320, 240
        cv2.circle(image_data, (center_x, center_y), 10, (0, 255, 0), -1)
        
        # Add target indicator
        target_relative = self.target_pose[:3] - self.drone_pose[:3]
        target_pixel_x = int(center_x + target_relative[0] * 10)
        target_pixel_y = int(center_y - target_relative[1] * 10)
        
        if 0 <= target_pixel_x < 640 and 0 <= target_pixel_y < 480:
            cv2.circle(image_data, (target_pixel_x, target_pixel_y), 5, (255, 0, 0), -1)
        
        image_msg.data = image_data.tobytes()
        self.camera_publisher.publish(image_msg)
    
    def _publish_lidar_data(self):
        """Publish LiDAR scan data."""
        scan_msg = LaserScan()
        scan_msg.header.stamp = self.get_clock().now().to_msg()
        scan_msg.header.frame_id = 'tedd_lidar'
        
        # LiDAR parameters
        scan_msg.angle_min = -np.pi
        scan_msg.angle_max = np.pi
        scan_msg.angle_increment = 0.01
        scan_msg.range_min = 0.1
        scan_msg.range_max = 30.0
        
        # Generate scan data
        num_rays = int((scan_msg.angle_max - scan_msg.angle_min) / scan_msg.angle_increment)
        ranges = []
        
        for i in range(num_rays):
            angle = scan_msg.angle_min + i * scan_msg.angle_increment
            
            # Calculate ray direction
            ray_dir = np.array([np.cos(angle), np.sin(angle), 0])
            
            # Find intersection with obstacles
            min_distance = scan_msg.range_max
            
            for obstacle in self.obstacles + self.dynamic_obstacles:
                distance = self._ray_obstacle_intersection(
                    self.drone_pose[:3], ray_dir, obstacle
                )
                if distance is not None:
                    min_distance = min(min_distance, distance)
            
            ranges.append(min_distance)
        
        scan_msg.ranges = ranges
        self.lidar_publisher.publish(scan_msg)
    
    def _publish_pose_data(self):
        """Publish pose and odometry data."""
        # Publish pose
        pose_msg = PoseStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = 'world'
        
        pose_msg.pose.position.x = self.drone_pose[0]
        pose_msg.pose.position.y = self.drone_pose[1]
        pose_msg.pose.position.z = self.drone_pose[2]
        
        roll, pitch, yaw = self.drone_pose[3:]
        pose_msg.pose.orientation = self._euler_to_quaternion(roll, pitch, yaw)
        
        self.pose_publisher.publish(pose_msg)
        
        # Publish odometry
        odom_msg = Odometry()
        odom_msg.header.stamp = self.get_clock().now().to_msg()
        odom_msg.header.frame_id = 'world'
        odom_msg.child_frame_id = 'tedd_base_link'
        
        odom_msg.pose.pose = pose_msg.pose
        
        odom_msg.twist.twist.linear.x = self.drone_velocity[0]
        odom_msg.twist.twist.linear.y = self.drone_velocity[1]
        odom_msg.twist.twist.linear.z = self.drone_velocity[2]
        
        odom_msg.twist.twist.angular.x = self.drone_angular_velocity[0]
        odom_msg.twist.twist.angular.y = self.drone_angular_velocity[1]
        odom_msg.twist.twist.angular.z = self.drone_angular_velocity[2]
        
        self.odometry_publisher.publish(odom_msg)
        
        # Publish transform
        self._publish_transform()
    
    def _publish_transform(self):
        """Publish transform from world to drone."""
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = 'world'
        transform.child_frame_id = 'tedd_base_link'
        
        transform.transform.translation.x = self.drone_pose[0]
        transform.transform.translation.y = self.drone_pose[1]
        transform.transform.translation.z = self.drone_pose[2]
        
        roll, pitch, yaw = self.drone_pose[3:]
        transform.transform.rotation = self._euler_to_quaternion(roll, pitch, yaw)
        
        self.tf_broadcaster.sendTransform(transform)
    
    def _update_mission_progress(self):
        """Update mission progress and waypoint navigation."""
        if not self.mission_active or not self.mission_waypoints:
            return
        
        current_waypoint = self.mission_waypoints[self.current_waypoint_index]
        distance_to_waypoint = np.linalg.norm(
            current_waypoint[:3] - self.drone_pose[:3]
        )
        
        if distance_to_waypoint < 2.0:  # Within 2 meters
            self.current_waypoint_index += 1
            if self.current_waypoint_index >= len(self.mission_waypoints):
                self.mission_active = False
                self.get_logger().info("Mission completed!")
    
    def _cmd_vel_callback(self, msg: Twist):
        """Handle velocity command messages."""
        self.current_cmd_vel = np.array([
            msg.linear.x, msg.linear.y, msg.linear.z,
            msg.angular.x, msg.angular.y, msg.angular.z
        ])
    
    def _target_callback(self, msg: PoseStamped):
        """Handle target pose messages."""
        self.target_pose = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z,
            0.0, 0.0, 0.0  # Orientation not used for target
        ])
    
    def _mission_callback(self, msg: String):
        """Handle mission command messages."""
        mission_data = msg.data
        # Parse mission data and set waypoints
        # This would be implemented based on mission format
        pass
    
    def _ray_obstacle_intersection(self, origin: np.ndarray, direction: np.ndarray, 
                                  obstacle: Dict[str, Any]) -> Optional[float]:
        """Calculate intersection between ray and obstacle."""
        # Simplified sphere intersection
        obstacle_pos = obstacle['position']
        obstacle_radius = obstacle['radius']
        
        # Ray-sphere intersection
        oc = origin - obstacle_pos
        a = np.dot(direction, direction)
        b = 2.0 * np.dot(oc, direction)
        c = np.dot(oc, oc) - obstacle_radius**2
        
        discriminant = b**2 - 4*a*c
        
        if discriminant < 0:
            return None
        
        t1 = (-b - np.sqrt(discriminant)) / (2*a)
        t2 = (-b + np.sqrt(discriminant)) / (2*a)
        
        if t1 > 0:
            return t1
        elif t2 > 0:
            return t2
        else:
            return None
    
    def _euler_to_quaternion(self, roll: float, pitch: float, yaw: float):
        """Convert Euler angles to quaternion."""
        from geometry_msgs.msg import Quaternion
        
        cy = np.cos(yaw * 0.5)
        sy = np.sin(yaw * 0.5)
        cp = np.cos(pitch * 0.5)
        sp = np.sin(pitch * 0.5)
        cr = np.cos(roll * 0.5)
        sr = np.sin(roll * 0.5)
        
        quat = Quaternion()
        quat.w = cr * cp * cy + sr * sp * sy
        quat.x = sr * cp * cy - cr * sp * sy
        quat.y = cr * sp * cy + sr * cp * sy
        quat.z = cr * cp * sy - sr * sp * cy
        
        return quat
    
    def _normalize_angles(self, angles: np.ndarray) -> np.ndarray:
        """Normalize angles to [-π, π] range."""
        normalized = np.copy(angles)
        for i in range(len(angles)):
            while normalized[i] > np.pi:
                normalized[i] -= 2 * np.pi
            while normalized[i] < -np.pi:
                normalized[i] += 2 * np.pi
        return normalized
    
    def add_static_obstacle(self, position: np.ndarray, radius: float):
        """Add a static obstacle to the simulation."""
        obstacle = {
            'position': position,
            'radius': radius,
            'type': 'static'
        }
        self.obstacles.append(obstacle)
        logger.info(f"Added static obstacle at {position} with radius {radius}")
    
    def add_dynamic_obstacle(self, position: np.ndarray, radius: float, velocity: np.ndarray):
        """Add a dynamic obstacle to the simulation."""
        obstacle = {
            'position': position,
            'radius': radius,
            'velocity': velocity,
            'type': 'dynamic'
        }
        self.dynamic_obstacles.append(obstacle)
        logger.info(f"Added dynamic obstacle at {position} with velocity {velocity}")
    
    def set_mission_waypoints(self, waypoints: List[np.ndarray]):
        """Set mission waypoints."""
        self.mission_waypoints = waypoints
        self.current_waypoint_index = 0
        self.mission_active = True
        logger.info(f"Mission set with {len(waypoints)} waypoints")
    
    def get_simulation_state(self) -> Dict[str, Any]:
        """Get current simulation state."""
        return {
            'drone_pose': self.drone_pose.tolist(),
            'drone_velocity': self.drone_velocity.tolist(),
            'target_pose': self.target_pose.tolist(),
            'mission_active': self.mission_active,
            'current_waypoint': self.current_waypoint_index,
            'obstacles': len(self.obstacles),
            'dynamic_obstacles': len(self.dynamic_obstacles)
        }


def main():
    """Main function to run the Gazebo simulator."""
    rclpy.init()
    
    # Create simulator node
    simulator = TEDDGazeboSimulator()
    
    # Add some sample obstacles
    simulator.add_static_obstacle(np.array([5.0, 3.0, 2.0), 1.5)
    simulator.add_static_obstacle(np.array([8.0, -2.0, 3.0), 2.0)
    simulator.add_dynamic_obstacle(np.array([3.0, 0.0, 1.5), 1.0, np.array([0.5, 0.0, 0.0]))
    
    # Set mission waypoints
    waypoints = [
        np.array([5.0, 0.0, 2.0]),
        np.array([10.0, 5.0, 3.0]),
        np.array([15.0, 0.0, 2.0])
    ]
    simulator.set_mission_waypoints(waypoints)
    
    try:
        logger.info("Starting TEDD Gazebo Simulator...")
        rclpy.spin(simulator)
    except KeyboardInterrupt:
        logger.info("Simulator stopped by user")
    finally:
        simulator.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
