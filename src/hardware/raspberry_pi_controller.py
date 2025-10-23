"""
Raspberry Pi hardware controller for TEDD drone system.

This module provides comprehensive hardware control capabilities
for Raspberry Pi 5 integration with camera systems, sensors,
and flight control components.
"""

import time
import threading
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
from enum import Enum
from loguru import logger

# Hardware imports (with fallbacks for development)
try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False
    logger.warning("RPi.GPIO not available - running in simulation mode")

try:
    from picamera2 import Picamera2
    from libcamera import controls
    CAMERA_AVAILABLE = True
except ImportError:
    CAMERA_AVAILABLE = False
    logger.warning("Picamera2 not available - running in simulation mode")

try:
    from adafruit_servokit import ServoKit
    SERVO_AVAILABLE = True
except ImportError:
    SERVO_AVAILABLE = False
    logger.warning("Adafruit ServoKit not available - running in simulation mode")


class HardwareStatus(Enum):
    """Hardware status enumeration."""
    INITIALIZING = "initializing"
    READY = "ready"
    ERROR = "error"
    DISCONNECTED = "disconnected"


@dataclass
class SensorData:
    """Container for sensor data."""
    timestamp: float
    accelerometer: Tuple[float, float, float]
    gyroscope: Tuple[float, float, float]
    magnetometer: Tuple[float, float, float]
    barometer: float
    temperature: float
    humidity: float


@dataclass
class CameraData:
    """Container for camera data."""
    timestamp: float
    image: np.ndarray
    resolution: Tuple[int, int]
    format: str
    exposure_time: float
    iso: int


class RaspberryPiController:
    """
    Comprehensive Raspberry Pi controller for TEDD drone.
    
    Manages all hardware components including cameras, sensors,
    servos, and communication interfaces.
    """
    
    def __init__(self, 
                 camera_resolution: Tuple[int, int] = (640, 480),
                 camera_fps: int = 30,
                 sensor_update_rate: float = 100.0):
        """
        Initialize the Raspberry Pi controller.
        
        Args:
            camera_resolution: Camera resolution (width, height)
            camera_fps: Camera frame rate
            sensor_update_rate: Sensor update rate in Hz
        """
        self.camera_resolution = camera_resolution
        self.camera_fps = camera_fps
        self.sensor_update_rate = sensor_update_rate
        
        # Hardware status
        self.status = HardwareStatus.INITIALIZING
        self.hardware_available = {
            'gpio': GPIO_AVAILABLE,
            'camera': CAMERA_AVAILABLE,
            'servo': SERVO_AVAILABLE
        }
        
        # Hardware components
        self.camera = None
        self.servo_kit = None
        self.gpio_pins = {}
        
        # Data storage
        self.sensor_data = SensorData(0, (0, 0, 0), (0, 0, 0), (0, 0, 0), 0, 0, 0)
        self.camera_data = None
        
        # Threading
        self.sensor_thread = None
        self.camera_thread = None
        self.running = False
        
        # Callbacks
        self.sensor_callbacks = []
        self.camera_callbacks = []
        
        # Initialize hardware
        self._initialize_hardware()
        
        logger.info("Raspberry Pi controller initialized")
    
    def _initialize_hardware(self):
        """Initialize all hardware components."""
        try:
            # Initialize GPIO
            if self.hardware_available['gpio']:
                self._initialize_gpio()
            
            # Initialize camera
            if self.hardware_available['camera']:
                self._initialize_camera()
            
            # Initialize servos
            if self.hardware_available['servo']:
                self._initialize_servos()
            
            self.status = HardwareStatus.READY
            logger.info("Hardware initialization completed")
            
        except Exception as e:
            self.status = HardwareStatus.ERROR
            logger.error(f"Hardware initialization failed: {e}")
    
    def _initialize_gpio(self):
        """Initialize GPIO pins."""
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        
        # Define GPIO pin assignments
        self.gpio_pins = {
            'led_status': 18,
            'led_error': 19,
            'button_emergency': 20,
            'buzzer': 21,
            'motor_enable': 22,
            'sensor_power': 23
        }
        
        # Setup output pins
        for pin_name, pin_num in self.gpio_pins.items():
            if 'led' in pin_name or 'buzzer' in pin_name or 'motor' in pin_name or 'sensor' in pin_name:
                GPIO.setup(pin_num, GPIO.OUT)
        
        # Setup input pins
        GPIO.setup(self.gpio_pins['button_emergency'], GPIO.IN, pull_up_down=GPIO.PUD_UP)
        
        logger.info("GPIO initialized")
    
    def _initialize_camera(self):
        """Initialize camera system."""
        try:
            self.camera = Picamera2()
            
            # Configure camera
            camera_config = self.camera.create_still_configuration(
                main={"size": self.camera_resolution, "format": "RGB888"},
                lores={"size": (320, 240), "format": "YUV420"}
            )
            
            self.camera.configure(camera_config)
            self.camera.start()
            
            # Set camera controls
            self.camera.set_controls({
                "ExposureTime": 10000,  # 10ms exposure
                "AnalogueGain": 1.0,
                "AeEnable": True,
                "AwbEnable": True
            })
            
            logger.info("Camera initialized")
            
        except Exception as e:
            logger.error(f"Camera initialization failed: {e}")
            self.hardware_available['camera'] = False
    
    def _initialize_servos(self):
        """Initialize servo control system."""
        try:
            self.servo_kit = ServoKit(channels=16)
            
            # Configure servo parameters
            for i in range(16):
                self.servo_kit.servo[i].set_pulse_width_range(500, 2500)
            
            logger.info("Servo system initialized")
            
        except Exception as e:
            logger.error(f"Servo initialization failed: {e}")
            self.hardware_available['servo'] = False
    
    def start_sensors(self):
        """Start sensor data collection."""
        if self.sensor_thread and self.sensor_thread.is_alive():
            return
        
        self.running = True
        self.sensor_thread = threading.Thread(target=self._sensor_loop, daemon=True)
        self.sensor_thread.start()
        
        logger.info("Sensor data collection started")
    
    def start_camera(self):
        """Start camera data collection."""
        if not self.hardware_available['camera']:
            logger.warning("Camera not available")
            return
        
        if self.camera_thread and self.camera_thread.is_alive():
            return
        
        self.camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.camera_thread.start()
        
        logger.info("Camera data collection started")
    
    def _sensor_loop(self):
        """Main sensor data collection loop."""
        dt = 1.0 / self.sensor_update_rate
        
        while self.running:
            try:
                # Simulate sensor data (in practice, read from actual sensors)
                sensor_data = self._read_sensor_data()
                
                # Update sensor data
                self.sensor_data = sensor_data
                
                # Notify callbacks
                for callback in self.sensor_callbacks:
                    try:
                        callback(sensor_data)
                    except Exception as e:
                        logger.error(f"Sensor callback error: {e}")
                
                time.sleep(dt)
                
            except Exception as e:
                logger.error(f"Sensor loop error: {e}")
                time.sleep(0.1)
    
    def _camera_loop(self):
        """Main camera data collection loop."""
        dt = 1.0 / self.camera_fps
        
        while self.running and self.hardware_available['camera']:
            try:
                # Capture image
                image = self.camera.capture_array()
                
                # Create camera data
                camera_data = CameraData(
                    timestamp=time.time(),
                    image=image,
                    resolution=self.camera_resolution,
                    format="RGB888",
                    exposure_time=0.01,
                    iso=100
                )
                
                # Update camera data
                self.camera_data = camera_data
                
                # Notify callbacks
                for callback in self.camera_callbacks:
                    try:
                        callback(camera_data)
                    except Exception as e:
                        logger.error(f"Camera callback error: {e}")
                
                time.sleep(dt)
                
            except Exception as e:
                logger.error(f"Camera loop error: {e}")
                time.sleep(0.1)
    
    def _read_sensor_data(self) -> SensorData:
        """Read sensor data from hardware."""
        # Simulate sensor readings (in practice, read from actual sensors)
        current_time = time.time()
        
        # Simulate accelerometer (with some noise)
        accel = (
            np.random.normal(0, 0.1),
            np.random.normal(0, 0.1),
            np.random.normal(-9.81, 0.1)  # Gravity
        )
        
        # Simulate gyroscope
        gyro = (
            np.random.normal(0, 0.01),
            np.random.normal(0, 0.01),
            np.random.normal(0, 0.01)
        )
        
        # Simulate magnetometer
        mag = (
            np.random.normal(0, 0.1),
            np.random.normal(0, 0.1),
            np.random.normal(0, 0.1)
        )
        
        # Simulate barometer
        baro = 101325 + np.random.normal(0, 10)  # Standard atmospheric pressure
        
        # Simulate temperature and humidity
        temp = 20.0 + np.random.normal(0, 1.0)
        humidity = 50.0 + np.random.normal(0, 5.0)
        
        return SensorData(
            timestamp=current_time,
            accelerometer=accel,
            gyroscope=gyro,
            magnetometer=mag,
            barometer=baro,
            temperature=temp,
            humidity=humidity
        )
    
    def set_servo_angle(self, channel: int, angle: float):
        """Set servo angle for specified channel."""
        if not self.hardware_available['servo']:
            logger.warning("Servo system not available")
            return
        
        try:
            # Clamp angle to valid range
            angle = np.clip(angle, 0, 180)
            self.servo_kit.servo[channel].angle = angle
            logger.debug(f"Servo {channel} set to {angle} degrees")
            
        except Exception as e:
            logger.error(f"Failed to set servo {channel}: {e}")
    
    def set_led(self, led_name: str, state: bool):
        """Set LED state."""
        if not self.hardware_available['gpio']:
            logger.warning("GPIO not available")
            return
        
        try:
            pin = self.gpio_pins.get(led_name)
            if pin:
                GPIO.output(pin, GPIO.HIGH if state else GPIO.LOW)
                logger.debug(f"LED {led_name} set to {state}")
            
        except Exception as e:
            logger.error(f"Failed to set LED {led_name}: {e}")
    
    def set_buzzer(self, frequency: float, duration: float):
        """Control buzzer."""
        if not self.hardware_available['gpio']:
            logger.warning("GPIO not available")
            return
        
        try:
            pin = self.gpio_pins['buzzer']
            
            # Simple buzzer control (in practice, use PWM for frequency)
            GPIO.output(pin, GPIO.HIGH)
            time.sleep(duration)
            GPIO.output(pin, GPIO.LOW)
            
            logger.debug(f"Buzzer activated for {duration}s at {frequency}Hz")
            
        except Exception as e:
            logger.error(f"Failed to control buzzer: {e}")
    
    def read_emergency_button(self) -> bool:
        """Read emergency button state."""
        if not self.hardware_available['gpio']:
            return False
        
        try:
            pin = self.gpio_pins['button_emergency']
            return not GPIO.input(pin)  # Inverted logic for pull-up
            
        except Exception as e:
            logger.error(f"Failed to read emergency button: {e}")
            return False
    
    def add_sensor_callback(self, callback: Callable[[SensorData], None]):
        """Add sensor data callback."""
        self.sensor_callbacks.append(callback)
        logger.info("Sensor callback added")
    
    def add_camera_callback(self, callback: Callable[[CameraData], None]):
        """Add camera data callback."""
        self.camera_callbacks.append(callback)
        logger.info("Camera callback added")
    
    def get_sensor_data(self) -> SensorData:
        """Get latest sensor data."""
        return self.sensor_data
    
    def get_camera_data(self) -> Optional[CameraData]:
        """Get latest camera data."""
        return self.camera_data
    
    def get_hardware_status(self) -> Dict[str, Any]:
        """Get hardware status information."""
        return {
            'status': self.status.value,
            'hardware_available': self.hardware_available,
            'sensor_data_rate': self.sensor_update_rate,
            'camera_fps': self.camera_fps,
            'camera_resolution': self.camera_resolution,
            'running': self.running
        }
    
    def stop(self):
        """Stop all hardware operations."""
        self.running = False
        
        # Wait for threads to finish
        if self.sensor_thread and self.sensor_thread.is_alive():
            self.sensor_thread.join(timeout=1.0)
        
        if self.camera_thread and self.camera_thread.is_alive():
            self.camera_thread.join(timeout=1.0)
        
        # Cleanup hardware
        if self.hardware_available['camera'] and self.camera:
            self.camera.stop()
            self.camera.close()
        
        if self.hardware_available['gpio']:
            GPIO.cleanup()
        
        logger.info("Hardware controller stopped")
    
    def __del__(self):
        """Destructor to ensure cleanup."""
        self.stop()


def main():
    """Main function for testing hardware controller."""
    # Configure logging
    logger.add("logs/hardware.log", rotation="1 day", retention="7 days")
    
    # Create controller
    controller = RaspberryPiController()
    
    # Add callbacks for testing
    def sensor_callback(sensor_data):
        logger.info(f"Sensor data: Accel={sensor_data.accelerometer}, "
                   f"Gyro={sensor_data.gyroscope}, Temp={sensor_data.temperature:.1f}°C")
    
    def camera_callback(camera_data):
        logger.info(f"Camera data: {camera_data.resolution}, {camera_data.format}")
    
    controller.add_sensor_callback(sensor_callback)
    controller.add_camera_callback(camera_callback)
    
    try:
        # Start hardware
        controller.start_sensors()
        controller.start_camera()
        
        # Test hardware functions
        controller.set_led('led_status', True)
        controller.set_servo_angle(0, 90)
        controller.set_buzzer(1000, 0.5)
        
        # Run for a while
        logger.info("Hardware controller running... Press Ctrl+C to stop")
        time.sleep(10)
        
    except KeyboardInterrupt:
        logger.info("Stopping hardware controller...")
    finally:
        controller.stop()


if __name__ == "__main__":
    main()
