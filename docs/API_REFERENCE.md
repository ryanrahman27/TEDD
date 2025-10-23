# TEDD API Reference

This document provides comprehensive API documentation for the TEDD (Targeted Express Delivery Drone) system.

## Table of Contents

1. [Obstacle Avoidance API](#obstacle-avoidance-api)
2. [Reinforcement Learning API](#reinforcement-learning-api)
3. [Simulation API](#simulation-api)
4. [Hardware Integration API](#hardware-integration-api)
5. [Navigation API](#navigation-api)
6. [Mission Planning API](#mission-planning-api)

## Obstacle Avoidance API

### ObstacleDetector

The main class for real-time obstacle detection using OpenCV.

#### Constructor

```python
ObstacleDetector(camera_resolution: Tuple[int, int] = (640, 480))
```

**Parameters:**
- `camera_resolution`: Camera resolution (width, height)

#### Methods

##### `detect_obstacles(frame: np.ndarray, depth_map: Optional[np.ndarray] = None) -> List[Obstacle]`

Detect obstacles in the given frame.

**Parameters:**
- `frame`: Input camera frame
- `depth_map`: Optional depth information

**Returns:**
- List of detected obstacles

**Example:**
```python
detector = ObstacleDetector()
obstacles = detector.detect_obstacles(camera_frame)
```

##### `get_safe_direction(obstacles: List[Obstacle], current_heading: float) -> float`

Calculate safe flight direction based on detected obstacles.

**Parameters:**
- `obstacles`: List of detected obstacles
- `current_heading`: Current drone heading in degrees

**Returns:**
- Recommended heading in degrees

### Obstacle

Data class representing a detected obstacle.

#### Attributes

- `center: Tuple[int, int]` - Obstacle center position
- `width: int` - Obstacle width
- `height: int` - Obstacle height
- `distance: float` - Distance to obstacle
- `confidence: float` - Detection confidence
- `obstacle_type: str` - Type of obstacle

### NavigationController

Advanced navigation controller for autonomous drone flight.

#### Constructor

```python
NavigationController(max_speed: float = 5.0, safety_distance: float = 2.0)
```

**Parameters:**
- `max_speed`: Maximum flight speed in m/s
- `safety_distance`: Minimum safety distance from obstacles in meters

#### Methods

##### `update_state(position: np.ndarray, heading: float, obstacles: List[Obstacle], target: Optional[np.ndarray] = None) -> FlightCommand`

Update navigation state and generate flight commands.

**Parameters:**
- `position`: Current drone position (x, y, z)
- `heading`: Current heading in degrees
- `obstacles`: List of detected obstacles
- `target`: Target position (optional)

**Returns:**
- Flight command with velocity and heading

##### `set_target(target_position: np.ndarray)`

Set navigation target.

**Parameters:**
- `target_position`: Target position

##### `get_navigation_status() -> dict`

Get current navigation status.

**Returns:**
- Dictionary with navigation status information

## Reinforcement Learning API

### DroneNavigationEnv

Custom OpenAI Gym environment for drone navigation training.

#### Constructor

```python
DroneNavigationEnv(world_size: Tuple[float, float, float] = (100.0, 100.0, 50.0),
                  max_speed: float = 10.0,
                  max_angular_velocity: float = 2.0,
                  obstacle_density: float = 0.1,
                  wind_enabled: bool = True)
```

**Parameters:**
- `world_size`: Size of the 3D world (x, y, z) in meters
- `max_speed`: Maximum drone speed in m/s
- `max_angular_velocity`: Maximum angular velocity in rad/s
- `obstacle_density`: Density of obstacles (0.0 to 1.0)
- `wind_enabled`: Whether to include wind effects

#### Methods

##### `reset() -> np.ndarray`

Reset the environment to initial state.

**Returns:**
- Initial observation

##### `step(action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]`

Execute one step in the environment.

**Parameters:**
- `action`: Action vector from the agent

**Returns:**
- Tuple of (observation, reward, done, info)

##### `render(mode: str = 'human')`

Render the environment.

**Parameters:**
- `mode`: Render mode ('human' or 'rgb_array')

### DroneAgent

Deep RL agent for autonomous drone navigation.

#### Constructor

```python
DroneAgent(algorithm: str = 'PPO', env: gym.Env = None, model_path: Optional[str] = None)
```

**Parameters:**
- `algorithm`: RL algorithm to use ('PPO', 'SAC', 'TD3')
- `env`: Training environment
- `model_path`: Path to pre-trained model

#### Methods

##### `train(total_timesteps: int = 100000, eval_freq: int = 10000, save_freq: int = 50000, model_save_path: str = "models/drone_agent") -> Dict[str, Any]`

Train the RL agent.

**Parameters:**
- `total_timesteps`: Total training timesteps
- `eval_freq`: Evaluation frequency
- `save_freq`: Model save frequency
- `model_save_path`: Path to save trained model

**Returns:**
- Training statistics

##### `predict(observation: np.ndarray, deterministic: bool = True) -> Tuple[np.ndarray, np.ndarray]`

Predict action for given observation.

**Parameters:**
- `observation`: Current state observation
- `deterministic`: Whether to use deterministic policy

**Returns:**
- Tuple of (action, value)

##### `evaluate(n_episodes: int = 10) -> Dict[str, float]`

Evaluate the trained agent.

**Parameters:**
- `n_episodes`: Number of evaluation episodes

**Returns:**
- Evaluation metrics

##### `save_model(path: str)`

Save the trained model.

**Parameters:**
- `path`: Path to save model

##### `load_model(path: str)`

Load a pre-trained model.

**Parameters:**
- `path`: Path to load model from

## Simulation API

### TEDDGazeboSimulator

Comprehensive Gazebo simulation environment for TEDD drone.

#### Constructor

```python
TEDDGazeboSimulator(node_name: str = 'tedd_gazebo_simulator')
```

**Parameters:**
- `node_name`: Name of the ROS2 node

#### Methods

##### `add_static_obstacle(position: np.ndarray, radius: float)`

Add a static obstacle to the simulation.

**Parameters:**
- `position`: Obstacle position
- `radius`: Obstacle radius

##### `add_dynamic_obstacle(position: np.ndarray, radius: float, velocity: np.ndarray)`

Add a dynamic obstacle to the simulation.

**Parameters:**
- `position`: Initial obstacle position
- `radius`: Obstacle radius
- `velocity`: Obstacle velocity

##### `set_mission_waypoints(waypoints: List[np.ndarray])`

Set mission waypoints.

**Parameters:**
- `waypoints`: List of waypoint positions

##### `get_simulation_state() -> Dict[str, Any]`

Get current simulation state.

**Returns:**
- Dictionary with simulation state information

### TEDDSimulationRunner

Comprehensive simulation runner for TEDD system.

#### Constructor

```python
TEDDSimulationRunner(node_name: str = 'tedd_simulation_runner')
```

**Parameters:**
- `node_name`: Name of the ROS2 node

#### Methods

##### `load_rl_agent(model_path: str, algorithm: str = 'PPO')`

Load a trained RL agent.

**Parameters:**
- `model_path`: Path to model file
- `algorithm`: RL algorithm used

##### `start_mission(waypoints: List[np.ndarray])`

Start a new mission.

**Parameters:**
- `waypoints`: List of mission waypoints

##### `stop_simulation()`

Stop the simulation.

##### `get_performance_report() -> Dict[str, Any]`

Get performance report.

**Returns:**
- Dictionary with performance metrics

## Hardware Integration API

### RaspberryPiController

Comprehensive Raspberry Pi controller for TEDD drone.

#### Constructor

```python
RaspberryPiController(camera_resolution: Tuple[int, int] = (640, 480),
                     camera_fps: int = 30,
                     sensor_update_rate: float = 100.0)
```

**Parameters:**
- `camera_resolution`: Camera resolution (width, height)
- `camera_fps`: Camera frame rate
- `sensor_update_rate`: Sensor update rate in Hz

#### Methods

##### `start_sensors()`

Start sensor data collection.

##### `start_camera()`

Start camera data collection.

##### `set_servo_angle(channel: int, angle: float)`

Set servo angle for specified channel.

**Parameters:**
- `channel`: Servo channel number
- `angle`: Servo angle in degrees

##### `set_led(led_name: str, state: bool)`

Set LED state.

**Parameters:**
- `led_name`: LED name
- `state`: LED state (True/False)

##### `set_buzzer(frequency: float, duration: float)`

Control buzzer.

**Parameters:**
- `frequency`: Buzzer frequency in Hz
- `duration`: Buzzer duration in seconds

##### `read_emergency_button() -> bool`

Read emergency button state.

**Returns:**
- True if emergency button is pressed

##### `add_sensor_callback(callback: Callable[[SensorData], None])`

Add sensor data callback.

**Parameters:**
- `callback`: Callback function for sensor data

##### `add_camera_callback(callback: Callable[[CameraData], None])`

Add camera data callback.

**Parameters:**
- `callback`: Callback function for camera data

##### `get_sensor_data() -> SensorData`

Get latest sensor data.

**Returns:**
- Latest sensor data

##### `get_camera_data() -> Optional[CameraData]`

Get latest camera data.

**Returns:**
- Latest camera data or None

##### `get_hardware_status() -> Dict[str, Any]`

Get hardware status information.

**Returns:**
- Dictionary with hardware status

##### `stop()`

Stop all hardware operations.

### FlightController

Advanced flight controller for TEDD drone.

#### Constructor

```python
FlightController(hardware_controller: RaspberryPiController)
```

**Parameters:**
- `hardware_controller`: Raspberry Pi hardware controller

#### Methods

##### `arm() -> bool`

Arm the drone for flight.

**Returns:**
- True if armed successfully

##### `disarm()`

Disarm the drone.

##### `set_flight_mode(mode: FlightMode)`

Set flight mode.

**Parameters:**
- `mode`: Flight mode

##### `execute_flight_command(command: FlightCommand)`

Execute flight command.

**Parameters:**
- `command`: Flight command to execute

##### `set_mission_waypoints(waypoints: List[np.ndarray])`

Set mission waypoints.

**Parameters:**
- `waypoints`: List of waypoint positions

##### `get_flight_state() -> FlightState`

Get current flight state.

**Returns:**
- Current flight state

##### `get_flight_status() -> Dict[str, Any]`

Get flight status information.

**Returns:**
- Dictionary with flight status

## Navigation API

### AutonomousNavigator

Advanced autonomous navigation system for TEDD drone.

#### Constructor

```python
AutonomousNavigator(obstacle_detector: ObstacleDetector,
                   navigation_controller: NavigationController,
                   flight_controller: FlightController)
```

**Parameters:**
- `obstacle_detector`: Obstacle detection system
- `navigation_controller`: Navigation controller
- `flight_controller`: Flight controller

#### Methods

##### `start_mission(mission: Mission) -> bool`

Start a new mission.

**Parameters:**
- `mission`: Mission to execute

**Returns:**
- True if mission started successfully

##### `pause_mission()`

Pause current mission.

##### `resume_mission()`

Resume paused mission.

##### `cancel_mission()`

Cancel current mission.

##### `execute_navigation_step()`

Execute one navigation step.

##### `add_mission_callback(callback: Callable[[str, Any], None])`

Add mission callback.

**Parameters:**
- `callback`: Callback function for mission events

##### `add_status_callback(callback: Callable[[NavigationState], None])`

Add status callback.

**Parameters:**
- `callback`: Callback function for status updates

##### `get_navigation_state() -> NavigationState`

Get current navigation state.

**Returns:**
- Current navigation state

##### `get_performance_metrics() -> Dict[str, Any]`

Get performance metrics.

**Returns:**
- Dictionary with performance metrics

##### `get_current_mission() -> Optional[Mission]`

Get current mission.

**Returns:**
- Current mission or None

## Mission Planning API

### MissionPlanner

Advanced mission planning system for TEDD drone.

#### Constructor

```python
MissionPlanner()
```

#### Methods

##### `create_mission(request: MissionRequest) -> Optional[Mission]`

Create a mission from request.

**Parameters:**
- `request`: Mission request

**Returns:**
- Created mission or None if creation failed

##### `create_delivery_mission(start_position: np.ndarray, delivery_positions: List[np.ndarray], constraints: MissionConstraints) -> Mission`

Create a delivery mission.

**Parameters:**
- `start_position`: Starting position
- `delivery_positions`: List of delivery positions
- `constraints`: Mission constraints

**Returns:**
- Created delivery mission

##### `create_surveillance_mission(start_position: np.ndarray, surveillance_positions: List[np.ndarray], constraints: MissionConstraints) -> Mission`

Create a surveillance mission.

**Parameters:**
- `start_position`: Starting position
- `surveillance_positions`: List of surveillance positions
- `constraints`: Mission constraints

**Returns:**
- Created surveillance mission

##### `create_search_rescue_mission(start_position: np.ndarray, search_positions: List[np.ndarray], constraints: MissionConstraints) -> Mission`

Create a search and rescue mission.

**Parameters:**
- `start_position`: Starting position
- `search_positions`: List of search positions
- `constraints`: Mission constraints

**Returns:**
- Created search and rescue mission

##### `validate_mission(mission: Mission) -> bool`

Validate mission parameters.

**Parameters:**
- `mission`: Mission to validate

**Returns:**
- True if mission is valid

##### `estimate_mission_duration(mission: Mission) -> float`

Estimate mission duration.

**Parameters:**
- `mission`: Mission to estimate

**Returns:**
- Estimated duration in seconds

##### `estimate_mission_distance(mission: Mission) -> float`

Estimate mission distance.

**Parameters:**
- `mission`: Mission to estimate

**Returns:**
- Estimated distance in meters

## Data Structures

### MissionRequest

Data class for mission requests.

#### Attributes

- `id: str` - Mission ID
- `type: MissionType` - Mission type
- `priority: MissionPriority` - Mission priority
- `start_position: np.ndarray` - Starting position
- `target_positions: List[np.ndarray]` - Target positions
- `constraints: MissionConstraints` - Mission constraints
- `required_actions: List[str]` - Required actions
- `deadline: Optional[float]` - Mission deadline
- `description: str` - Mission description

### MissionConstraints

Data class for mission constraints.

#### Attributes

- `max_altitude: float` - Maximum altitude
- `min_altitude: float` - Minimum altitude
- `max_speed: float` - Maximum speed
- `min_speed: float` - Minimum speed
- `max_distance: float` - Maximum distance
- `max_flight_time: float` - Maximum flight time
- `weather_conditions: List[str]` - Weather conditions
- `no_fly_zones: List[Tuple[np.ndarray, float]]` - No-fly zones
- `restricted_areas: List[Tuple[np.ndarray, np.ndarray]]` - Restricted areas

### Waypoint

Data class for waypoints.

#### Attributes

- `position: np.ndarray` - Waypoint position
- `heading: float` - Waypoint heading
- `altitude: float` - Waypoint altitude
- `speed: float` - Approach speed
- `action: str` - Action to perform
- `tolerance: float` - Position tolerance
- `timestamp: float` - Arrival time

### Mission

Data class for missions.

#### Attributes

- `id: str` - Mission ID
- `name: str` - Mission name
- `waypoints: List[Waypoint]` - Mission waypoints
- `priority: int` - Mission priority
- `status: MissionStatus` - Mission status
- `created_time: float` - Creation time
- `start_time: Optional[float]` - Start time
- `end_time: Optional[float]` - End time
- `max_altitude: float` - Maximum altitude
- `max_speed: float` - Maximum speed
- `safety_radius: float` - Safety radius

## Enumerations

### MissionType

- `DELIVERY` - Delivery mission
- `SURVEILLANCE` - Surveillance mission
- `SEARCH_RESCUE` - Search and rescue mission
- `MAPPING` - Mapping mission
- `INSPECTION` - Inspection mission
- `PATROL` - Patrol mission

### MissionPriority

- `LOW` - Low priority
- `MEDIUM` - Medium priority
- `HIGH` - High priority
- `CRITICAL` - Critical priority
- `EMERGENCY` - Emergency priority

### MissionStatus

- `IDLE` - Idle state
- `PLANNING` - Planning state
- `EXECUTING` - Executing state
- `PAUSED` - Paused state
- `COMPLETED` - Completed state
- `FAILED` - Failed state
- `CANCELLED` - Cancelled state

### NavigationMode

- `MANUAL` - Manual control
- `WAYPOINT` - Waypoint navigation
- `FOLLOW_PATH` - Path following
- `SEARCH_PATTERN` - Search pattern
- `RETURN_HOME` - Return to home
- `EMERGENCY` - Emergency mode

### FlightMode

- `MANUAL` - Manual control
- `STABILIZE` - Stabilize mode
- `ALT_HOLD` - Altitude hold
- `AUTO` - Autonomous mode
- `RTL` - Return to launch
- `LAND` - Landing mode
- `EMERGENCY` - Emergency mode

## Error Handling

All API methods may raise the following exceptions:

- `ValueError` - Invalid parameter values
- `RuntimeError` - Runtime errors
- `FileNotFoundError` - File not found
- `PermissionError` - Permission denied
- `ConnectionError` - Connection errors

## Examples

### Basic Obstacle Avoidance

```python
from src.obstacle_avoidance import ObstacleDetector, NavigationController
import cv2

# Initialize components
detector = ObstacleDetector()
controller = NavigationController()

# Capture frame
cap = cv2.VideoCapture(0)
ret, frame = cap.read()

# Detect obstacles
obstacles = detector.detect_obstacles(frame)

# Generate navigation command
command = controller.update_state(
    position=np.array([0, 0, 0]),
    heading=0.0,
    obstacles=obstacles
)

print(f"Flight command: {command}")
```

### Training RL Agent

```python
from src.reinforcement_learning import DroneNavigationEnv, DroneAgent

# Create environment
env = DroneNavigationEnv()

# Create agent
agent = DroneAgent(algorithm='PPO', env=env)

# Train agent
training_stats = agent.train(
    total_timesteps=100000,
    eval_freq=10000,
    model_save_path="models/drone_agent"
)

print(f"Training completed: {training_stats}")
```

### Mission Planning

```python
from src.navigation import MissionPlanner, MissionRequest, MissionType, MissionPriority
from src.navigation import MissionConstraints
import numpy as np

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
print(f"Mission created: {mission.id}")
```

### Hardware Control

```python
from src.hardware import RaspberryPiController, FlightController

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
    
    # Execute flight command
    from src.hardware.flight_controller import FlightCommand
    command = FlightCommand(
        throttle=0.5,
        roll=0.0,
        pitch=0.0,
        yaw=0.0,
        mode=FlightMode.STABILIZE,
        timestamp=time.time()
    )
    
    flight_controller.execute_flight_command(command)
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
