"""
Flight controller for TEDD drone system.

This module provides comprehensive flight control capabilities
including attitude control, position control, and autonomous
flight management.
"""

import time
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum
from loguru import logger

from .raspberry_pi_controller import RaspberryPiController, SensorData, CameraData


class FlightMode(Enum):
    """Flight mode enumeration."""
    MANUAL = "manual"
    STABILIZE = "stabilize"
    ALT_HOLD = "alt_hold"
    AUTO = "auto"
    RTL = "rtl"
    LAND = "land"
    EMERGENCY = "emergency"


@dataclass
class FlightState:
    """Current flight state."""
    position: np.ndarray  # x, y, z
    velocity: np.ndarray  # vx, vy, vz
    attitude: np.ndarray  # roll, pitch, yaw
    angular_velocity: np.ndarray  # roll_rate, pitch_rate, yaw_rate
    altitude: float
    heading: float
    mode: FlightMode
    armed: bool
    battery_voltage: float
    signal_strength: float


@dataclass
class FlightCommand:
    """Flight command structure."""
    throttle: float  # 0-1
    roll: float      # -1 to 1
    pitch: float     # -1 to 1
    yaw: float       # -1 to 1
    mode: FlightMode
    timestamp: float


class FlightController:
    """
    Advanced flight controller for TEDD drone.
    
    Provides comprehensive flight control including attitude control,
    position control, autonomous navigation, and safety systems.
    """
    
    def __init__(self, hardware_controller: RaspberryPiController):
        """
        Initialize the flight controller.
        
        Args:
            hardware_controller: Raspberry Pi hardware controller
        """
        self.hardware = hardware_controller
        
        # Flight state
        self.flight_state = FlightState(
            position=np.zeros(3),
            velocity=np.zeros(3),
            attitude=np.zeros(3),
            angular_velocity=np.zeros(3),
            altitude=0.0,
            heading=0.0,
            mode=FlightMode.MANUAL,
            armed=False,
            battery_voltage=12.6,
            signal_strength=100.0
        )
        
        # Control parameters
        self.max_altitude = 50.0  # meters
        self.max_speed = 10.0     # m/s
        self.max_angular_velocity = 2.0  # rad/s
        
        # PID controllers
        self._setup_pid_controllers()
        
        # Safety systems
        self.emergency_landing = False
        self.failsafe_active = False
        self.last_heartbeat = time.time()
        
        # Mission data
        self.mission_waypoints = []
        self.current_waypoint_index = 0
        self.mission_active = False
        
        # Setup hardware callbacks
        self._setup_hardware_callbacks()
        
        logger.info("Flight controller initialized")
    
    def _setup_pid_controllers(self):
        """Setup PID controllers for flight control."""
        # Attitude PID controllers
        self.attitude_pid = {
            'roll': {'kp': 1.0, 'ki': 0.1, 'kd': 0.05, 'integral': 0.0, 'prev_error': 0.0},
            'pitch': {'kp': 1.0, 'ki': 0.1, 'kd': 0.05, 'integral': 0.0, 'prev_error': 0.0},
            'yaw': {'kp': 2.0, 'ki': 0.1, 'kd': 0.1, 'integral': 0.0, 'prev_error': 0.0}
        }
        
        # Position PID controllers
        self.position_pid = {
            'x': {'kp': 1.0, 'ki': 0.1, 'kd': 0.05, 'integral': 0.0, 'prev_error': 0.0},
            'y': {'kp': 1.0, 'ki': 0.1, 'kd': 0.05, 'integral': 0.0, 'prev_error': 0.0},
            'z': {'kp': 1.0, 'ki': 0.1, 'kd': 0.05, 'integral': 0.0, 'prev_error': 0.0}
        }
        
        # Velocity PID controllers
        self.velocity_pid = {
            'vx': {'kp': 1.0, 'ki': 0.1, 'kd': 0.05, 'integral': 0.0, 'prev_error': 0.0},
            'vy': {'kp': 1.0, 'ki': 0.1, 'kd': 0.05, 'integral': 0.0, 'prev_error': 0.0},
            'vz': {'kp': 1.0, 'ki': 0.1, 'kd': 0.05, 'integral': 0.0, 'prev_error': 0.0}
        }
    
    def _setup_hardware_callbacks(self):
        """Setup hardware data callbacks."""
        self.hardware.add_sensor_callback(self._sensor_callback)
        self.hardware.add_camera_callback(self._camera_callback)
    
    def _sensor_callback(self, sensor_data: SensorData):
        """Handle sensor data updates."""
        # Update flight state with sensor data
        self.flight_state.attitude = self._calculate_attitude(sensor_data)
        self.flight_state.angular_velocity = sensor_data.gyroscope
        self.flight_state.altitude = self._calculate_altitude(sensor_data)
        
        # Update position (simplified integration)
        dt = 0.01  # Assume 100Hz update rate
        self.flight_state.velocity += sensor_data.accelerometer * dt
        self.flight_state.position += self.flight_state.velocity * dt
        
        # Update heading
        self.flight_state.heading = self.flight_state.attitude[2]
        
        # Check safety conditions
        self._check_safety_conditions()
    
    def _camera_callback(self, camera_data: CameraData):
        """Handle camera data updates."""
        # Process camera data for visual navigation
        # This would integrate with obstacle avoidance system
        pass
    
    def _calculate_attitude(self, sensor_data: SensorData) -> np.ndarray:
        """Calculate attitude from sensor data."""
        # Simplified attitude calculation
        # In practice, use complementary filter or Kalman filter
        
        # Use accelerometer for pitch and roll
        accel = np.array(sensor_data.accelerometer)
        
        # Calculate pitch and roll from accelerometer
        pitch = np.arctan2(accel[0], np.sqrt(accel[1]**2 + accel[2]**2))
        roll = np.arctan2(accel[1], accel[2])
        
        # Use gyroscope for yaw (simplified)
        yaw = self.flight_state.attitude[2] + sensor_data.gyroscope[2] * 0.01
        
        return np.array([roll, pitch, yaw])
    
    def _calculate_altitude(self, sensor_data: SensorData) -> float:
        """Calculate altitude from barometer."""
        # Simplified altitude calculation
        # In practice, use proper barometric altitude formula
        sea_level_pressure = 101325.0  # Pa
        current_pressure = sensor_data.barometer
        
        # Barometric altitude formula
        altitude = 44330.0 * (1.0 - (current_pressure / sea_level_pressure) ** 0.1903)
        
        return altitude
    
    def _check_safety_conditions(self):
        """Check safety conditions and activate failsafe if needed."""
        # Check altitude limits
        if self.flight_state.altitude > self.max_altitude:
            logger.warning("Maximum altitude exceeded")
            self._activate_failsafe()
        
        # Check battery voltage
        if self.flight_state.battery_voltage < 10.0:  # Critical voltage
            logger.warning("Low battery voltage")
            self._activate_failsafe()
        
        # Check signal strength
        if self.flight_state.signal_strength < 20.0:  # Weak signal
            logger.warning("Weak signal strength")
            self._activate_failsafe()
        
        # Check emergency button
        if self.hardware.read_emergency_button():
            logger.warning("Emergency button pressed")
            self._activate_emergency_landing()
    
    def _activate_failsafe(self):
        """Activate failsafe mode."""
        self.failsafe_active = True
        self.flight_state.mode = FlightMode.RTL
        logger.warning("Failsafe activated - returning to launch")
    
    def _activate_emergency_landing(self):
        """Activate emergency landing."""
        self.emergency_landing = True
        self.flight_state.mode = FlightMode.LAND
        logger.warning("Emergency landing activated")
    
    def arm(self) -> bool:
        """Arm the drone for flight."""
        if self.failsafe_active or self.emergency_landing:
            logger.error("Cannot arm - safety systems active")
            return False
        
        if self.flight_state.battery_voltage < 11.0:
            logger.error("Cannot arm - low battery")
            return False
        
        self.flight_state.armed = True
        logger.info("Drone armed")
        return True
    
    def disarm(self):
        """Disarm the drone."""
        self.flight_state.armed = False
        self.flight_state.mode = FlightMode.MANUAL
        logger.info("Drone disarmed")
    
    def set_flight_mode(self, mode: FlightMode):
        """Set flight mode."""
        if not self.flight_state.armed and mode != FlightMode.MANUAL:
            logger.warning("Cannot set flight mode - drone not armed")
            return
        
        self.flight_state.mode = mode
        logger.info(f"Flight mode set to {mode.value}")
    
    def execute_flight_command(self, command: FlightCommand):
        """Execute flight command."""
        if not self.flight_state.armed:
            logger.warning("Cannot execute command - drone not armed")
            return
        
        # Check for emergency conditions
        if self.emergency_landing:
            command = self._get_emergency_command()
        elif self.failsafe_active:
            command = self._get_failsafe_command()
        
        # Execute command based on flight mode
        if self.flight_state.mode == FlightMode.MANUAL:
            self._execute_manual_command(command)
        elif self.flight_state.mode == FlightMode.STABILIZE:
            self._execute_stabilize_command(command)
        elif self.flight_state.mode == FlightMode.ALT_HOLD:
            self._execute_alt_hold_command(command)
        elif self.flight_state.mode == FlightMode.AUTO:
            self._execute_auto_command(command)
        elif self.flight_state.mode == FlightMode.RTL:
            self._execute_rtl_command()
        elif self.flight_state.mode == FlightMode.LAND:
            self._execute_land_command()
    
    def _execute_manual_command(self, command: FlightCommand):
        """Execute manual flight command."""
        # Direct control - no stabilization
        self._set_motor_outputs(command.throttle, command.roll, command.pitch, command.yaw)
    
    def _execute_stabilize_command(self, command: FlightCommand):
        """Execute stabilize mode command."""
        # Attitude stabilization
        roll_output = self._pid_control(self.attitude_pid['roll'], command.roll - self.flight_state.attitude[0])
        pitch_output = self._pid_control(self.attitude_pid['pitch'], command.pitch - self.flight_state.attitude[1])
        yaw_output = self._pid_control(self.attitude_pid['yaw'], command.yaw - self.flight_state.attitude[2])
        
        self._set_motor_outputs(command.throttle, roll_output, pitch_output, yaw_output)
    
    def _execute_alt_hold_command(self, command: FlightCommand):
        """Execute altitude hold mode command."""
        # Altitude control
        alt_error = command.throttle - self.flight_state.altitude
        throttle_output = self._pid_control(self.position_pid['z'], alt_error)
        
        # Attitude control
        roll_output = self._pid_control(self.attitude_pid['roll'], command.roll - self.flight_state.attitude[0])
        pitch_output = self._pid_control(self.attitude_pid['pitch'], command.pitch - self.flight_state.attitude[1])
        yaw_output = self._pid_control(self.attitude_pid['yaw'], command.yaw - self.flight_state.attitude[2])
        
        self._set_motor_outputs(throttle_output, roll_output, pitch_output, yaw_output)
    
    def _execute_auto_command(self, command: FlightCommand):
        """Execute autonomous mode command."""
        if not self.mission_active:
            logger.warning("No active mission")
            return
        
        # Navigate to current waypoint
        if self.current_waypoint_index < len(self.mission_waypoints):
            target = self.mission_waypoints[self.current_waypoint_index]
            self._navigate_to_waypoint(target)
        else:
            # Mission complete
            self.mission_active = False
            self.set_flight_mode(FlightMode.LAND)
    
    def _execute_rtl_command(self):
        """Execute return to launch command."""
        # Navigate to home position (0, 0, 0)
        home_position = np.array([0.0, 0.0, 0.0])
        self._navigate_to_waypoint(home_position)
    
    def _execute_land_command(self):
        """Execute landing command."""
        # Descend to ground
        target_altitude = 0.0
        alt_error = target_altitude - self.flight_state.altitude
        throttle_output = self._pid_control(self.position_pid['z'], alt_error)
        
        # Maintain level attitude
        roll_output = self._pid_control(self.attitude_pid['roll'], 0 - self.flight_state.attitude[0])
        pitch_output = self._pid_control(self.attitude_pid['pitch'], 0 - self.flight_state.attitude[1])
        yaw_output = self._pid_control(self.attitude_pid['yaw'], 0 - self.flight_state.attitude[2])
        
        self._set_motor_outputs(throttle_output, roll_output, pitch_output, yaw_output)
    
    def _navigate_to_waypoint(self, target: np.ndarray):
        """Navigate to target waypoint."""
        # Calculate position error
        pos_error = target - self.flight_state.position
        
        # Position control
        vx_target = self._pid_control(self.position_pid['x'], pos_error[0])
        vy_target = self._pid_control(self.position_pid['y'], pos_error[1])
        vz_target = self._pid_control(self.position_pid['z'], pos_error[2])
        
        # Velocity control
        vx_output = self._pid_control(self.velocity_pid['vx'], vx_target - self.flight_state.velocity[0])
        vy_output = self._pid_control(self.velocity_pid['vy'], vy_target - self.flight_state.velocity[1])
        vz_output = self._pid_control(self.velocity_pid['vz'], vz_target - self.flight_state.velocity[2])
        
        # Convert to attitude commands
        roll_command = np.clip(vx_output, -1, 1)
        pitch_command = np.clip(vy_output, -1, 1)
        throttle_command = np.clip(vz_output, 0, 1)
        
        self._set_motor_outputs(throttle_command, roll_command, pitch_command, 0)
    
    def _get_emergency_command(self) -> FlightCommand:
        """Get emergency landing command."""
        return FlightCommand(
            throttle=0.3,  # Reduce throttle
            roll=0.0,
            pitch=0.0,
            yaw=0.0,
            mode=FlightMode.EMERGENCY,
            timestamp=time.time()
        )
    
    def _get_failsafe_command(self) -> FlightCommand:
        """Get failsafe command."""
        return FlightCommand(
            throttle=0.5,  # Maintain altitude
            roll=0.0,
            pitch=0.0,
            yaw=0.0,
            mode=FlightMode.RTL,
            timestamp=time.time()
        )
    
    def _set_motor_outputs(self, throttle: float, roll: float, pitch: float, yaw: float):
        """Set motor outputs."""
        # Clamp values
        throttle = np.clip(throttle, 0, 1)
        roll = np.clip(roll, -1, 1)
        pitch = np.clip(pitch, -1, 1)
        yaw = np.clip(yaw, -1, 1)
        
        # Calculate individual motor outputs (quadcopter configuration)
        motor_outputs = [
            throttle + roll + pitch + yaw,  # Motor 1
            throttle - roll + pitch - yaw,  # Motor 2
            throttle - roll - pitch + yaw,  # Motor 3
            throttle + roll - pitch - yaw   # Motor 4
        ]
        
        # Clamp motor outputs
        motor_outputs = [np.clip(output, 0, 1) for output in motor_outputs]
        
        # Set servo outputs (motors controlled via servos)
        for i, output in enumerate(motor_outputs):
            angle = output * 180  # Convert to servo angle
            self.hardware.set_servo_angle(i, angle)
    
    def _pid_control(self, pid_params: Dict[str, float], error: float) -> float:
        """PID control implementation."""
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
        
        return np.clip(output, -1, 1)
    
    def set_mission_waypoints(self, waypoints: List[np.ndarray]):
        """Set mission waypoints."""
        self.mission_waypoints = waypoints
        self.current_waypoint_index = 0
        self.mission_active = True
        logger.info(f"Mission set with {len(waypoints)} waypoints")
    
    def get_flight_state(self) -> FlightState:
        """Get current flight state."""
        return self.flight_state
    
    def get_flight_status(self) -> Dict[str, Any]:
        """Get flight status information."""
        return {
            'armed': self.flight_state.armed,
            'mode': self.flight_state.mode.value,
            'altitude': self.flight_state.altitude,
            'position': self.flight_state.position.tolist(),
            'velocity': self.flight_state.velocity.tolist(),
            'attitude': self.flight_state.attitude.tolist(),
            'battery_voltage': self.flight_state.battery_voltage,
            'signal_strength': self.flight_state.signal_strength,
            'mission_active': self.mission_active,
            'current_waypoint': self.current_waypoint_index,
            'failsafe_active': self.failsafe_active,
            'emergency_landing': self.emergency_landing
        }


def main():
    """Main function for testing flight controller."""
    # Configure logging
    logger.add("logs/flight_controller.log", rotation="1 day", retention="7 days")
    
    # Create hardware controller
    hardware = RaspberryPiController()
    
    # Create flight controller
    flight_controller = FlightController(hardware)
    
    try:
        # Start hardware
        hardware.start_sensors()
        hardware.start_camera()
        
        # Arm the drone
        if flight_controller.arm():
            logger.info("Drone armed successfully")
            
            # Set flight mode
            flight_controller.set_flight_mode(FlightMode.STABILIZE)
            
            # Test flight commands
            command = FlightCommand(
                throttle=0.5,
                roll=0.0,
                pitch=0.0,
                yaw=0.0,
                mode=FlightMode.STABILIZE,
                timestamp=time.time()
            )
            
            # Execute commands for a while
            for i in range(100):
                flight_controller.execute_flight_command(command)
                time.sleep(0.1)
            
            # Disarm
            flight_controller.disarm()
            
        else:
            logger.error("Failed to arm drone")
        
    except KeyboardInterrupt:
        logger.info("Stopping flight controller...")
    finally:
        hardware.stop()


if __name__ == "__main__":
    main()
