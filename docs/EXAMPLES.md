# TEDD Examples

This document provides comprehensive examples for using the TEDD (Targeted Express Delivery Drone) system.

## Table of Contents

1. [Basic Usage](#basic-usage)
2. [Obstacle Avoidance](#obstacle-avoidance)
3. [Reinforcement Learning](#reinforcement-learning)
4. [Simulation](#simulation)
5. [Hardware Integration](#hardware-integration)
6. [Navigation](#navigation)
7. [Mission Planning](#mission-planning)
8. [Advanced Examples](#advanced-examples)

## Basic Usage

### Simple Drone Control

```python
import numpy as np
import time
from src.hardware import RaspberryPiController, FlightController
from src.hardware.flight_controller import FlightMode, FlightCommand

# Initialize hardware
hardware = RaspberryPiController()
flight_controller = FlightController(hardware)

# Start hardware
hardware.start_sensors()
hardware.start_camera()

# Arm drone
if flight_controller.arm():
    print("Drone armed successfully")
    
    # Set flight mode
    flight_controller.set_flight_mode(FlightMode.STABILIZE)
    
    # Execute flight commands
    for i in range(100):
        command = FlightCommand(
            throttle=0.5,
            roll=0.0,
            pitch=0.0,
            yaw=0.0,
            mode=FlightMode.STABILIZE,
            timestamp=time.time()
        )
        
        flight_controller.execute_flight_command(command)
        time.sleep(0.1)
    
    # Disarm
    flight_controller.disarm()
    print("Drone disarmed")

# Stop hardware
hardware.stop()
```

### Camera Data Processing

```python
import cv2
import numpy as np
from src.hardware import RaspberryPiController

# Initialize hardware
hardware = RaspberryPiController()

# Add camera callback
def camera_callback(camera_data):
    # Process camera data
    image = camera_data.image
    
    # Apply image processing
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    
    # Display processed image
    cv2.imshow('Processed Image', edges)
    cv2.waitKey(1)

hardware.add_camera_callback(camera_callback)

# Start camera
hardware.start_camera()

# Run for a while
time.sleep(10)

# Stop hardware
hardware.stop()
```

## Obstacle Avoidance

### Real-time Obstacle Detection

```python
import cv2
import numpy as np
from src.obstacle_avoidance import ObstacleDetector, NavigationController

# Initialize components
detector = ObstacleDetector()
controller = NavigationController()

# Open camera
cap = cv2.VideoCapture(0)

while True:
    # Capture frame
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detect obstacles
    obstacles = detector.detect_obstacles(frame)
    
    # Generate navigation command
    command = controller.update_state(
        position=np.array([0, 0, 0]),
        heading=0.0,
        obstacles=obstacles
    )
    
    # Visualize results
    for obstacle in obstacles:
        x, y = obstacle.center
        w, h = obstacle.width, obstacle.height
        
        # Draw bounding box
        cv2.rectangle(frame, (x-w//2, y-h//2), (x+w//2, y+h//2), (0, 255, 0), 2)
        
        # Draw distance
        cv2.putText(frame, f"{obstacle.distance:.1f}m", 
                   (x-w//2, y-h//2-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Display frame
    cv2.imshow('Obstacle Detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### Advanced Obstacle Avoidance with Multiple Sensors

```python
import numpy as np
from src.obstacle_avoidance import ObstacleDetector, NavigationController
from src.hardware import RaspberryPiController

# Initialize components
hardware = RaspberryPiController()
detector = ObstacleDetector()
controller = NavigationController()

# Add sensor callbacks
def sensor_callback(sensor_data):
    # Process sensor data for obstacle detection
    # This would integrate with IMU, LiDAR, etc.
    pass

def camera_callback(camera_data):
    # Detect obstacles from camera
    obstacles = detector.detect_obstacles(camera_data.image)
    
    # Generate navigation command
    command = controller.update_state(
        position=np.array([0, 0, 0]),
        heading=0.0,
        obstacles=obstacles
    )
    
    # Execute command
    # This would be sent to flight controller
    print(f"Navigation command: {command}")

hardware.add_sensor_callback(sensor_callback)
hardware.add_camera_callback(camera_callback)

# Start hardware
hardware.start_sensors()
hardware.start_camera()

# Run for a while
time.sleep(30)

# Stop hardware
hardware.stop()
```

## Reinforcement Learning

### Training a Navigation Agent

```python
import numpy as np
from src.reinforcement_learning import DroneNavigationEnv, DroneAgent

# Create environment
env = DroneNavigationEnv(
    world_size=(100.0, 100.0, 50.0),
    max_speed=10.0,
    obstacle_density=0.1
)

# Create agent
agent = DroneAgent(algorithm='PPO', env=env)

# Train agent
training_stats = agent.train(
    total_timesteps=100000,
    eval_freq=10000,
    save_freq=50000,
    model_save_path="models/drone_agent_ppo"
)

print(f"Training completed: {training_stats}")

# Evaluate agent
eval_results = agent.evaluate(n_episodes=10)
print(f"Evaluation results: {eval_results}")
```

### Hyperparameter Optimization

```python
from src.reinforcement_learning import DroneNavigationEnv, DroneAgent
from src.reinforcement_learning.train import RLTrainingManager

# Create training manager
manager = RLTrainingManager({})

# Define parameter grid
param_grid = {
    'learning_rate': [1e-4, 3e-4, 1e-3],
    'gamma': [0.95, 0.99, 0.995],
    'total_timesteps': [50000, 100000]
}

# Environment configuration
env_config = {
    'world_size': (100.0, 100.0, 50.0),
    'max_speed': 10.0,
    'obstacle_density': 0.1
}

# Training configuration
training_config = {
    'total_timesteps': 100000,
    'eval_freq': 10000,
    'save_freq': 50000,
    'eval_episodes': 10
}

# Perform hyperparameter sweep
results = manager.hyperparameter_sweep(
    algorithm='PPO',
    env_config=env_config,
    param_grid=param_grid
)

print(f"Best parameters: {results['best_result']['params']}")
```

### Multi-Agent Training

```python
import numpy as np
from src.reinforcement_learning import DroneNavigationEnv, DroneAgent

# Create multiple environments
envs = [DroneNavigationEnv() for _ in range(4)]

# Create agents
agents = [DroneAgent(algorithm='PPO', env=env) for env in envs]

# Train agents in parallel
for i, agent in enumerate(agents):
    print(f"Training agent {i+1}")
    agent.train(
        total_timesteps=50000,
        model_save_path=f"models/agent_{i+1}"
    )

# Evaluate all agents
for i, agent in enumerate(agents):
    results = agent.evaluate(n_episodes=5)
    print(f"Agent {i+1} performance: {results['mean_reward']:.2f}")
```

## Simulation

### Basic Gazebo Simulation

```python
import rclpy
from src.simulation import TEDDGazeboSimulator

# Initialize ROS2
rclpy.init()

# Create simulator
simulator = TEDDGazeboSimulator()

# Add obstacles
simulator.add_static_obstacle(np.array([5.0, 3.0, 2.0]), 1.5)
simulator.add_static_obstacle(np.array([8.0, -2.0, 3.0]), 2.0)
simulator.add_dynamic_obstacle(
    np.array([3.0, 0.0, 1.5]), 1.0, np.array([0.5, 0.0, 0.0])
)

# Set mission waypoints
waypoints = [
    np.array([5.0, 0.0, 2.0]),
    np.array([10.0, 5.0, 3.0]),
    np.array([15.0, 0.0, 2.0])
]
simulator.set_mission_waypoints(waypoints)

# Run simulation
try:
    rclpy.spin(simulator)
except KeyboardInterrupt:
    print("Simulation stopped")

# Cleanup
simulator.destroy_node()
rclpy.shutdown()
```

### Advanced Simulation with RL Agent

```python
import rclpy
import numpy as np
from src.simulation import TEDDSimulationRunner
from src.reinforcement_learning import DroneAgent

# Initialize ROS2
rclpy.init()

# Create simulation runner
runner = TEDDSimulationRunner()

# Load trained RL agent
runner.load_rl_agent("models/drone_agent_ppo", "PPO")

# Set mission waypoints
waypoints = [
    np.array([5.0, 0.0, 2.0]),
    np.array([10.0, 5.0, 3.0]),
    np.array([15.0, 0.0, 2.0])
]

# Start mission
runner.start_mission(waypoints)

# Run simulation
try:
    rclpy.spin(runner)
except KeyboardInterrupt:
    print("Simulation stopped")

# Get performance report
report = runner.get_performance_report()
print(f"Performance report: {report}")

# Cleanup
runner.stop()
rclpy.shutdown()
```

### Custom Simulation Environment

```python
import numpy as np
from src.reinforcement_learning import DroneNavigationEnv

# Create custom environment
class CustomDroneEnv(DroneNavigationEnv):
    def __init__(self):
        super().__init__(
            world_size=(200.0, 200.0, 100.0),
            max_speed=15.0,
            obstacle_density=0.2,
            wind_enabled=True
        )
    
    def _generate_obstacles(self):
        """Generate custom obstacles."""
        obstacles = []
        
        # Add building obstacles
        for i in range(5):
            obstacle = {
                'position': np.array([
                    np.random.uniform(-50, 50),
                    np.random.uniform(-50, 50),
                    np.random.uniform(5, 20)
                ]),
                'radius': np.random.uniform(2, 8)
            }
            obstacles.append(obstacle)
        
        return obstacles

# Use custom environment
env = CustomDroneEnv()

# Test environment
obs = env.reset()
for _ in range(100):
    action = env.action_space.sample()
    obs, reward, done, info = env.step(action)
    if done:
        obs = env.reset()
```

## Hardware Integration

### Complete Hardware Control System

```python
import time
import numpy as np
from src.hardware import RaspberryPiController, FlightController
from src.hardware.flight_controller import FlightMode, FlightCommand

# Initialize hardware
hardware = RaspberryPiController()
flight_controller = FlightController(hardware)

# Add callbacks
def sensor_callback(sensor_data):
    print(f"Sensor data: Accel={sensor_data.accelerometer}, "
          f"Gyro={sensor_data.gyroscope}, Temp={sensor_data.temperature:.1f}°C")

def camera_callback(camera_data):
    print(f"Camera data: {camera_data.resolution}, {camera_data.format}")

hardware.add_sensor_callback(sensor_callback)
hardware.add_camera_callback(camera_callback)

# Start hardware
hardware.start_sensors()
hardware.start_camera()

# Test hardware functions
hardware.set_led('led_status', True)
hardware.set_servo_angle(0, 90)
hardware.set_buzzer(1000, 0.5)

# Arm drone
if flight_controller.arm():
    print("Drone armed successfully")
    
    # Set flight mode
    flight_controller.set_flight_mode(FlightMode.STABILIZE)
    
    # Execute flight commands
    for i in range(100):
        command = FlightCommand(
            throttle=0.5,
            roll=0.0,
            pitch=0.0,
            yaw=0.0,
            mode=FlightMode.STABILIZE,
            timestamp=time.time()
        )
        
        flight_controller.execute_flight_command(command)
        time.sleep(0.1)
    
    # Disarm
    flight_controller.disarm()

# Stop hardware
hardware.stop()
```

### Sensor Data Logging

```python
import json
import time
from src.hardware import RaspberryPiController

# Initialize hardware
hardware = RaspberryPiController()

# Data logging
sensor_data_log = []
camera_data_log = []

def sensor_callback(sensor_data):
    # Log sensor data
    sensor_data_log.append({
        'timestamp': sensor_data.timestamp,
        'accelerometer': sensor_data.accelerometer,
        'gyroscope': sensor_data.gyroscope,
        'magnetometer': sensor_data.magnetometer,
        'barometer': sensor_data.barometer,
        'temperature': sensor_data.temperature,
        'humidity': sensor_data.humidity
    })

def camera_callback(camera_data):
    # Log camera data
    camera_data_log.append({
        'timestamp': camera_data.timestamp,
        'resolution': camera_data.resolution,
        'format': camera_data.format,
        'exposure_time': camera_data.exposure_time,
        'iso': camera_data.iso
    })

hardware.add_sensor_callback(sensor_callback)
hardware.add_camera_callback(camera_callback)

# Start hardware
hardware.start_sensors()
hardware.start_camera()

# Run for a while
time.sleep(60)

# Save logged data
with open('sensor_data.json', 'w') as f:
    json.dump(sensor_data_log, f, indent=2)

with open('camera_data.json', 'w') as f:
    json.dump(camera_data_log, f, indent=2)

print(f"Logged {len(sensor_data_log)} sensor readings")
print(f"Logged {len(camera_data_log)} camera frames")

# Stop hardware
hardware.stop()
```

## Navigation

### Autonomous Mission Execution

```python
import numpy as np
from src.navigation import AutonomousNavigator, MissionPlanner
from src.navigation.mission_planner import MissionRequest, MissionType, MissionPriority, MissionConstraints
from src.obstacle_avoidance import ObstacleDetector, NavigationController
from src.hardware import RaspberryPiController, FlightController

# Initialize components
hardware = RaspberryPiController()
flight_controller = FlightController(hardware)
obstacle_detector = ObstacleDetector()
navigation_controller = NavigationController()
navigator = AutonomousNavigator(obstacle_detector, navigation_controller, flight_controller)

# Create mission planner
planner = MissionPlanner()

# Define mission constraints
constraints = MissionConstraints(
    max_altitude=50.0,
    min_altitude=5.0,
    max_speed=10.0,
    min_speed=2.0,
    max_distance=1000.0,
    max_flight_time=3600.0,
    weather_conditions=["clear"],
    no_fly_zones=[],
    restricted_areas=[]
)

# Create mission request
request = MissionRequest(
    id="delivery_001",
    type=MissionType.DELIVERY,
    priority=MissionPriority.MEDIUM,
    start_position=np.array([0, 0, 0]),
    target_positions=[np.array([10, 5, 2]), np.array([20, 10, 3])],
    constraints=constraints,
    required_actions=["deliver"],
    deadline=None,
    description="Package delivery mission"
)

# Create mission
mission = planner.create_mission(request)

if mission:
    print(f"Mission created: {mission.id}")
    
    # Start mission
    if navigator.start_mission(mission):
        print("Mission started successfully")
        
        # Execute navigation steps
        for i in range(1000):
            navigator.execute_navigation_step()
            time.sleep(0.1)
        
        print("Mission completed")
    else:
        print("Failed to start mission")
```

### Mission Monitoring

```python
import time
from src.navigation import AutonomousNavigator

# Initialize navigator
navigator = AutonomousNavigator(obstacle_detector, navigation_controller, flight_controller)

# Add mission callbacks
def mission_callback(event, data):
    print(f"Mission event: {event}")
    if event == 'waypoint_reached':
        print(f"Reached waypoint: {data.position}")
    elif event == 'mission_completed':
        print("Mission completed successfully")

def status_callback(navigation_state):
    print(f"Navigation state: {navigation_state.navigation_mode.value}")
    print(f"Mission status: {navigation_state.mission_status.value}")

navigator.add_mission_callback(mission_callback)
navigator.add_status_callback(status_callback)

# Start mission
if navigator.start_mission(mission):
    # Monitor mission progress
    while navigator.get_current_mission():
        state = navigator.get_navigation_state()
        print(f"Current position: {state.current_position}")
        print(f"Target position: {state.target_position}")
        print(f"Distance to target: {np.linalg.norm(state.target_position - state.current_position):.2f}m")
        
        navigator.execute_navigation_step()
        time.sleep(0.1)
```

## Mission Planning

### Delivery Mission Planning

```python
import numpy as np
from src.navigation import MissionPlanner
from src.navigation.mission_planner import MissionConstraints, MissionType, MissionPriority

# Create mission planner
planner = MissionPlanner()

# Define delivery locations
delivery_locations = [
    np.array([10, 5, 2]),
    np.array([20, 10, 3]),
    np.array([30, 15, 4])
]

# Define constraints
constraints = MissionConstraints(
    max_altitude=50.0,
    min_altitude=5.0,
    max_speed=10.0,
    min_speed=2.0,
    max_distance=1000.0,
    max_flight_time=3600.0,
    weather_conditions=["clear"],
    no_fly_zones=[],
    restricted_areas=[]
)

# Create delivery mission
mission = planner.create_delivery_mission(
    start_position=np.array([0, 0, 0]),
    delivery_positions=delivery_locations,
    constraints=constraints
)

if mission:
    print(f"Delivery mission created: {mission.id}")
    print(f"Number of waypoints: {len(mission.waypoints)}")
    print(f"Estimated duration: {planner.estimate_mission_duration(mission):.2f} seconds")
    print(f"Estimated distance: {planner.estimate_mission_distance(mission):.2f} meters")
```

### Surveillance Mission Planning

```python
import numpy as np
from src.navigation import MissionPlanner
from src.navigation.mission_planner import MissionConstraints, MissionType, MissionPriority

# Create mission planner
planner = MissionPlanner()

# Define surveillance locations
surveillance_locations = [
    np.array([5, 5, 20]),
    np.array([15, 10, 25]),
    np.array([25, 15, 30])
]

# Define constraints
constraints = MissionConstraints(
    max_altitude=100.0,
    min_altitude=10.0,
    max_speed=5.0,
    min_speed=1.0,
    max_distance=2000.0,
    max_flight_time=7200.0,
    weather_conditions=["clear", "partly_cloudy"],
    no_fly_zones=[],
    restricted_areas=[]
)

# Create surveillance mission
mission = planner.create_surveillance_mission(
    start_position=np.array([0, 0, 0]),
    surveillance_positions=surveillance_locations,
    constraints=constraints
)

if mission:
    print(f"Surveillance mission created: {mission.id}")
    print(f"Number of waypoints: {len(mission.waypoints)}")
    print(f"Estimated duration: {planner.estimate_mission_duration(mission):.2f} seconds")
    print(f"Estimated distance: {planner.estimate_mission_distance(mission):.2f} meters")
```

### Search and Rescue Mission Planning

```python
import numpy as np
from src.navigation import MissionPlanner
from src.navigation.mission_planner import MissionConstraints, MissionType, MissionPriority

# Create mission planner
planner = MissionPlanner()

# Define search areas
search_areas = [
    np.array([10, 10, 15]),
    np.array([20, 20, 15]),
    np.array([30, 30, 15])
]

# Define constraints
constraints = MissionConstraints(
    max_altitude=50.0,
    min_altitude=5.0,
    max_speed=8.0,
    min_speed=2.0,
    max_distance=1500.0,
    max_flight_time=5400.0,
    weather_conditions=["clear", "partly_cloudy", "overcast"],
    no_fly_zones=[],
    restricted_areas=[]
)

# Create search and rescue mission
mission = planner.create_search_rescue_mission(
    start_position=np.array([0, 0, 0]),
    search_positions=search_areas,
    constraints=constraints
)

if mission:
    print(f"Search and rescue mission created: {mission.id}")
    print(f"Number of waypoints: {len(mission.waypoints)}")
    print(f"Estimated duration: {planner.estimate_mission_duration(mission):.2f} seconds")
    print(f"Estimated distance: {planner.estimate_mission_distance(mission):.2f} meters")
```

## Advanced Examples

### Multi-Drone Coordination

```python
import numpy as np
import threading
import time
from src.navigation import AutonomousNavigator, MissionPlanner
from src.obstacle_avoidance import ObstacleDetector, NavigationController
from src.hardware import RaspberryPiController, FlightController

class MultiDroneCoordinator:
    def __init__(self, num_drones=3):
        self.num_drones = num_drones
        self.drones = []
        self.missions = []
        
        # Initialize drones
        for i in range(num_drones):
            hardware = RaspberryPiController()
            flight_controller = FlightController(hardware)
            obstacle_detector = ObstacleDetector()
            navigation_controller = NavigationController()
            navigator = AutonomousNavigator(obstacle_detector, navigation_controller, flight_controller)
            
            self.drones.append({
                'hardware': hardware,
                'flight_controller': flight_controller,
                'navigator': navigator,
                'id': f'drone_{i+1}'
            })
    
    def create_coordinated_mission(self, target_positions):
        """Create coordinated mission for multiple drones."""
        planner = MissionPlanner()
        
        # Divide target positions among drones
        positions_per_drone = len(target_positions) // self.num_drones
        
        for i, drone in enumerate(self.drones):
            start_idx = i * positions_per_drone
            end_idx = start_idx + positions_per_drone
            
            if i == self.num_drones - 1:  # Last drone gets remaining positions
                end_idx = len(target_positions)
            
            drone_positions = target_positions[start_idx:end_idx]
            
            # Create mission for this drone
            constraints = MissionConstraints(
                max_altitude=50.0,
                min_altitude=5.0,
                max_speed=10.0,
                min_speed=2.0,
                max_distance=1000.0,
                max_flight_time=3600.0,
                weather_conditions=["clear"],
                no_fly_zones=[],
                restricted_areas=[]
            )
            
            mission = planner.create_delivery_mission(
                start_position=np.array([0, 0, 0]),
                delivery_positions=drone_positions,
                constraints=constraints
            )
            
            if mission:
                self.missions.append(mission)
                print(f"Mission created for {drone['id']}: {len(drone_positions)} targets")
    
    def execute_coordinated_mission(self):
        """Execute coordinated mission."""
        # Start all drones
        for drone in self.drones:
            drone['hardware'].start_sensors()
            drone['hardware'].start_camera()
        
        # Start missions
        for i, (drone, mission) in enumerate(zip(self.drones, self.missions)):
            if drone['navigator'].start_mission(mission):
                print(f"Mission started for {drone['id']}")
            else:
                print(f"Failed to start mission for {drone['id']}")
        
        # Execute navigation steps
        for step in range(1000):
            for drone in self.drones:
                drone['navigator'].execute_navigation_step()
            time.sleep(0.1)
        
        # Stop all drones
        for drone in self.drones:
            drone['hardware'].stop()

# Use multi-drone coordinator
coordinator = MultiDroneCoordinator(num_drones=3)

# Define target positions
target_positions = [
    np.array([10, 5, 2]),
    np.array([20, 10, 3]),
    np.array([30, 15, 4]),
    np.array([40, 20, 5]),
    np.array([50, 25, 6]),
    np.array([60, 30, 7])
]

# Create coordinated mission
coordinator.create_coordinated_mission(target_positions)

# Execute coordinated mission
coordinator.execute_coordinated_mission()
```

### Real-time Performance Monitoring

```python
import time
import threading
import json
from src.navigation import AutonomousNavigator
from src.hardware import RaspberryPiController, FlightController

class PerformanceMonitor:
    def __init__(self, navigator):
        self.navigator = navigator
        self.monitoring = False
        self.performance_data = []
    
    def start_monitoring(self):
        """Start performance monitoring."""
        self.monitoring = True
        monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        monitor_thread.start()
    
    def stop_monitoring(self):
        """Stop performance monitoring."""
        self.monitoring = False
    
    def _monitor_loop(self):
        """Performance monitoring loop."""
        while self.monitoring:
            # Get navigation state
            state = self.navigator.get_navigation_state()
            
            # Get performance metrics
            metrics = self.navigator.get_performance_metrics()
            
            # Record performance data
            performance_data = {
                'timestamp': time.time(),
                'position': state.current_position.tolist(),
                'target_position': state.target_position.tolist(),
                'navigation_mode': state.navigation_mode.value,
                'mission_status': state.mission_status.value,
                'battery_level': state.battery_level,
                'signal_strength': state.signal_strength,
                'obstacles_detected': len(state.obstacles),
                'performance_metrics': metrics
            }
            
            self.performance_data.append(performance_data)
            
            # Print status
            print(f"Position: {state.current_position}")
            print(f"Target: {state.target_position}")
            print(f"Mode: {state.navigation_mode.value}")
            print(f"Battery: {state.battery_level}%")
            print(f"Signal: {state.signal_strength}%")
            print(f"Obstacles: {len(state.obstacles)}")
            print("-" * 40)
            
            time.sleep(1.0)
    
    def save_performance_data(self, filename):
        """Save performance data to file."""
        with open(filename, 'w') as f:
            json.dump(self.performance_data, f, indent=2)
        print(f"Performance data saved to {filename}")

# Initialize components
hardware = RaspberryPiController()
flight_controller = FlightController(hardware)
obstacle_detector = ObstacleDetector()
navigation_controller = NavigationController()
navigator = AutonomousNavigator(obstacle_detector, navigation_controller, flight_controller)

# Create performance monitor
monitor = PerformanceMonitor(navigator)

# Start monitoring
monitor.start_monitoring()

# Start mission
mission = planner.create_delivery_mission(
    start_position=np.array([0, 0, 0]),
    delivery_positions=[np.array([10, 5, 2]), np.array([20, 10, 3])],
    constraints=constraints
)

if mission and navigator.start_mission(mission):
    # Execute mission with monitoring
    for i in range(1000):
        navigator.execute_navigation_step()
        time.sleep(0.1)
    
    # Stop monitoring
    monitor.stop_monitoring()
    
    # Save performance data
    monitor.save_performance_data('performance_data.json')
```

### Custom Mission Actions

```python
import numpy as np
from src.navigation import MissionPlanner
from src.navigation.mission_planner import MissionConstraints, MissionType, MissionPriority

class CustomMissionPlanner(MissionPlanner):
    def __init__(self):
        super().__init__()
        self.custom_actions = {
            'photograph': self._generate_photograph_waypoints,
            'inspect': self._generate_inspection_waypoints,
            'deliver_package': self._generate_delivery_waypoints,
            'survey_area': self._generate_survey_waypoints
        }
    
    def _generate_photograph_waypoints(self, request):
        """Generate waypoints for photography mission."""
        waypoints = []
        
        for i, target in enumerate(request.target_positions):
            # Approach waypoint
            approach_waypoint = Waypoint(
                position=target + np.array([0, 0, 5]),
                heading=0.0,
                altitude=target[2] + 5,
                speed=request.constraints.min_speed,
                action="hover",
                tolerance=2.0,
                timestamp=time.time() + (i + 1) * 10.0
            )
            waypoints.append(approach_waypoint)
            
            # Photography waypoint
            photo_waypoint = Waypoint(
                position=target,
                heading=0.0,
                altitude=target[2],
                speed=request.constraints.min_speed,
                action="photograph",
                tolerance=1.0,
                timestamp=time.time() + (i + 1) * 10.0 + 5.0
            )
            waypoints.append(photo_waypoint)
        
        return waypoints
    
    def _generate_inspection_waypoints(self, request):
        """Generate waypoints for inspection mission."""
        waypoints = []
        
        for i, target in enumerate(request.target_positions):
            # Inspection waypoint
            inspection_waypoint = Waypoint(
                position=target,
                heading=0.0,
                altitude=target[2] if len(target) > 2 else 5.0,
                speed=request.constraints.min_speed,
                action="inspect",
                tolerance=1.0,
                timestamp=time.time() + (i + 1) * 30.0
            )
            waypoints.append(inspection_waypoint)
        
        return waypoints
    
    def _generate_delivery_waypoints(self, request):
        """Generate waypoints for package delivery."""
        waypoints = []
        
        for i, target in enumerate(request.target_positions):
            # Approach waypoint
            approach_waypoint = Waypoint(
                position=target + np.array([0, 0, 3]),
                heading=0.0,
                altitude=target[2] + 3,
                speed=request.constraints.min_speed,
                action="hover",
                tolerance=2.0,
                timestamp=time.time() + (i + 1) * 10.0
            )
            waypoints.append(approach_waypoint)
            
            # Delivery waypoint
            delivery_waypoint = Waypoint(
                position=target,
                heading=0.0,
                altitude=target[2],
                speed=request.constraints.min_speed,
                action="deliver_package",
                tolerance=0.5,
                timestamp=time.time() + (i + 1) * 10.0 + 5.0
            )
            waypoints.append(delivery_waypoint)
        
        return waypoints
    
    def _generate_survey_waypoints(self, request):
        """Generate waypoints for area survey."""
        waypoints = []
        
        for i, target in enumerate(request.target_positions):
            # Survey waypoint
            survey_waypoint = Waypoint(
                position=target,
                heading=0.0,
                altitude=target[2] if len(target) > 2 else 20.0,
                speed=request.constraints.min_speed,
                action="survey_area",
                tolerance=5.0,
                timestamp=time.time() + (i + 1) * 60.0
            )
            waypoints.append(survey_waypoint)
        
        return waypoints

# Use custom mission planner
planner = CustomMissionPlanner()

# Create custom mission
constraints = MissionConstraints(
    max_altitude=50.0,
    min_altitude=5.0,
    max_speed=10.0,
    min_speed=2.0,
    max_distance=1000.0,
    max_flight_time=3600.0,
    weather_conditions=["clear"],
    no_fly_zones=[],
    restricted_areas=[]
)

# Create photography mission
photography_mission = planner.create_mission(MissionRequest(
    id="photography_001",
    type=MissionType.INSPECTION,
    priority=MissionPriority.MEDIUM,
    start_position=np.array([0, 0, 0]),
    target_positions=[np.array([10, 5, 2]), np.array([20, 10, 3])],
    constraints=constraints,
    required_actions=["photograph"],
    deadline=None,
    description="Photography mission"
))

if photography_mission:
    print(f"Photography mission created: {photography_mission.id}")
    print(f"Number of waypoints: {len(photography_mission.waypoints)}")
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
