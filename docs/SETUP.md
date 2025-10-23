# TEDD Setup Guide

This guide provides comprehensive setup instructions for the Targeted Express Delivery Drone (TEDD) system.

## Table of Contents

1. [System Requirements](#system-requirements)
2. [Installation](#installation)
3. [Configuration](#configuration)
4. [Hardware Setup](#hardware-setup)
5. [Software Setup](#software-setup)
6. [Testing](#testing)
7. [Troubleshooting](#troubleshooting)

## System Requirements

### Hardware Requirements

#### Minimum Requirements
- **Raspberry Pi 5** (4GB RAM recommended)
- **Camera Module** (Raspberry Pi Camera v2 or better)
- **IMU Sensor** (MPU6050 or better)
- **GPS Module** (optional, for outdoor navigation)
- **LiDAR Sensor** (optional, for obstacle detection)
- **Servo Motors** (4x for quadcopter control)
- **ESC Controllers** (4x for motor control)
- **Battery** (11.1V LiPo recommended)
- **Frame** (quadcopter frame)

#### Recommended Requirements
- **Raspberry Pi 5** (8GB RAM)
- **High-resolution Camera** (4K capable)
- **Advanced IMU** (9-axis with magnetometer)
- **RTK GPS** (for precise positioning)
- **3D LiDAR** (for advanced obstacle detection)
- **Advanced Flight Controller** (Pixhawk or similar)

### Software Requirements

#### Operating System
- **Raspberry Pi OS** (64-bit recommended)
- **Ubuntu 20.04+** (for development)
- **ROS2 Humble** (for simulation)

#### Python Requirements
- **Python 3.8+**
- **OpenCV 4.5+**
- **TensorFlow 2.8+**
- **NumPy 1.21+**
- **SciPy 1.7+**

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/TEDD.git
cd TEDD
```

### 2. Install System Dependencies

#### On Raspberry Pi OS

```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install Python dependencies
sudo apt install python3-pip python3-venv python3-dev -y

# Install OpenCV dependencies
sudo apt install libopencv-dev python3-opencv -y

# Install ROS2 Humble (for simulation)
sudo apt install software-properties-common -y
sudo add-apt-repository universe
sudo apt update && sudo apt install curl -y
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null
sudo apt update
sudo apt install ros-humble-desktop -y
```

#### On Ubuntu

```bash
# Install Python dependencies
sudo apt install python3-pip python3-venv python3-dev -y

# Install OpenCV
sudo apt install libopencv-dev python3-opencv -y

# Install ROS2 Humble
sudo apt install software-properties-common -y
sudo add-apt-repository universe
sudo apt update && sudo apt install curl -y
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null
sudo apt update
sudo apt install ros-humble-desktop -y
```

### 3. Create Python Virtual Environment

```bash
# Create virtual environment
python3 -m venv tedd_env

# Activate virtual environment
source tedd_env/bin/activate

# Upgrade pip
pip install --upgrade pip
```

### 4. Install Python Dependencies

```bash
# Install core dependencies
pip install -r requirements.txt

# Install additional dependencies for hardware
pip install RPi.GPIO picamera2 adafruit-circuitpython-servokit

# Install ROS2 Python dependencies
pip install rclpy geometry-msgs sensor-msgs nav-msgs tf2-ros
```

### 5. Install TensorFlow (with GPU support if available)

```bash
# For CPU only
pip install tensorflow

# For GPU support (if NVIDIA GPU available)
pip install tensorflow-gpu
```

## Configuration

### 1. Environment Variables

Create a `.env` file in the project root:

```bash
# Camera settings
CAMERA_RESOLUTION_WIDTH=640
CAMERA_RESOLUTION_HEIGHT=480
CAMERA_FPS=30

# Flight settings
MAX_ALTITUDE=50.0
MAX_SPEED=10.0
SAFETY_DISTANCE=2.0

# Hardware settings
GPIO_MODE=BCM
SERVO_CHANNELS=16

# Logging settings
LOG_LEVEL=INFO
LOG_FILE=logs/tedd.log

# Simulation settings
SIMULATION_MODE=false
GAZEBO_WORLD=worlds/tedd_world.world
```

### 2. Hardware Configuration

#### GPIO Pin Configuration

Edit `config/hardware_config.yaml`:

```yaml
gpio_pins:
  led_status: 18
  led_error: 19
  button_emergency: 20
  buzzer: 21
  motor_enable: 22
  sensor_power: 23

servo_channels:
  motor_1: 0
  motor_2: 1
  motor_3: 2
  motor_4: 3

camera_settings:
  resolution: [640, 480]
  fps: 30
  exposure_mode: "auto"
  white_balance: "auto"
```

#### Flight Controller Configuration

Edit `config/flight_controller_config.yaml`:

```yaml
pid_controllers:
  attitude:
    roll:
      kp: 1.0
      ki: 0.1
      kd: 0.05
    pitch:
      kp: 1.0
      ki: 0.1
      kd: 0.05
    yaw:
      kp: 2.0
      ki: 0.1
      kd: 0.1
  
  position:
    x:
      kp: 1.0
      ki: 0.1
      kd: 0.05
    y:
      kp: 1.0
      ki: 0.1
      kd: 0.05
    z:
      kp: 1.0
      ki: 0.1
      kd: 0.05

safety_limits:
  max_altitude: 50.0
  max_speed: 10.0
  max_angular_velocity: 2.0
  low_battery_threshold: 20.0
  weak_signal_threshold: 30.0
```

### 3. ROS2 Configuration

#### Source ROS2 Environment

Add to your `~/.bashrc`:

```bash
# ROS2 Humble
source /opt/ros/humble/setup.bash
source /usr/share/colcon_argcomplete/hook/colcon-argcomplete.bash
```

#### Create ROS2 Workspace

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws
colcon build
source install/setup.bash
```

## Hardware Setup

### 1. Raspberry Pi Setup

#### Enable Hardware Interfaces

```bash
# Enable camera
sudo raspi-config
# Navigate to Interface Options > Camera > Enable

# Enable I2C
sudo raspi-config
# Navigate to Interface Options > I2C > Enable

# Enable SPI
sudo raspi-config
# Navigate to Interface Options > SPI > Enable
```

#### Configure GPIO

```bash
# Add user to gpio group
sudo usermod -a -G gpio $USER

# Reboot to apply changes
sudo reboot
```

### 2. Camera Setup

#### Install Camera Module

1. Connect camera module to Raspberry Pi
2. Enable camera interface in `raspi-config`
3. Test camera:

```bash
# Test camera
libcamera-hello --list-cameras
libcamera-hello --timeout 5000
```

### 3. IMU Setup

#### Connect IMU Sensor

1. Connect MPU6050 to Raspberry Pi:
   - VCC → 3.3V
   - GND → GND
   - SCL → GPIO 3 (I2C)
   - SDA → GPIO 2 (I2C)

2. Test I2C connection:

```bash
# Install I2C tools
sudo apt install i2c-tools -y

# Scan for devices
sudo i2cdetect -y 1
```

### 4. Servo Setup

#### Connect Servo Motors

1. Connect servos to servo hat:
   - Motor 1 → Channel 0
   - Motor 2 → Channel 1
   - Motor 3 → Channel 2
   - Motor 4 → Channel 3

2. Test servo control:

```bash
# Run servo test
python src/hardware/test_servos.py
```

## Software Setup

### 1. Initialize TEDD System

```bash
# Initialize system
python src/initialize_system.py

# Test hardware
python src/hardware/test_hardware.py

# Test camera
python src/hardware/test_camera.py
```

### 2. Train RL Models

```bash
# Train obstacle avoidance model
python src/reinforcement_learning/train.py --algorithm PPO --timesteps 100000

# Train navigation model
python src/reinforcement_learning/train.py --algorithm SAC --timesteps 200000
```

### 3. Setup Simulation

```bash
# Start Gazebo simulation
ros2 launch tedd_simulation gazebo.launch.py

# Start TEDD simulation
python src/simulation/run_simulation.py
```

## Testing

### 1. Hardware Tests

#### Test Camera

```bash
python src/hardware/test_camera.py
```

#### Test IMU

```bash
python src/hardware/test_imu.py
```

#### Test Servos

```bash
python src/hardware/test_servos.py
```

### 2. Software Tests

#### Test Obstacle Avoidance

```bash
python src/obstacle_avoidance/main.py
```

#### Test Navigation

```bash
python src/navigation/test_navigation.py
```

#### Test RL Models

```bash
python src/reinforcement_learning/test_models.py
```

### 3. Integration Tests

#### Test Full System

```bash
python src/test_integration.py
```

#### Test Mission Planning

```bash
python src/navigation/test_mission_planning.py
```

## Troubleshooting

### Common Issues

#### 1. Camera Not Detected

**Problem**: Camera not found or not working

**Solutions**:
- Check camera connection
- Enable camera in `raspi-config`
- Update camera firmware: `sudo rpi-update`
- Check camera permissions: `sudo usermod -a -G video $USER`

#### 2. GPIO Permission Denied

**Problem**: Permission denied when accessing GPIO

**Solutions**:
- Add user to gpio group: `sudo usermod -a -G gpio $USER`
- Reboot system: `sudo reboot`
- Check GPIO permissions: `ls -l /dev/gpiomem`

#### 3. I2C Devices Not Found

**Problem**: I2C devices not detected

**Solutions**:
- Enable I2C in `raspi-config`
- Check I2C connection: `sudo i2cdetect -y 1`
- Install I2C tools: `sudo apt install i2c-tools -y`
- Check I2C permissions: `sudo usermod -a -G i2c $USER`

#### 4. TensorFlow Import Error

**Problem**: TensorFlow not importing correctly

**Solutions**:
- Reinstall TensorFlow: `pip uninstall tensorflow && pip install tensorflow`
- Check Python version: `python3 --version`
- Update pip: `pip install --upgrade pip`

#### 5. ROS2 Not Found

**Problem**: ROS2 commands not found

**Solutions**:
- Source ROS2: `source /opt/ros/humble/setup.bash`
- Add to bashrc: `echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc`
- Check ROS2 installation: `ros2 --version`

### Performance Optimization

#### 1. Increase Performance

- Use SSD instead of SD card
- Increase GPU memory split
- Disable unnecessary services
- Use hardware acceleration

#### 2. Reduce Latency

- Use real-time kernel
- Increase process priority
- Optimize camera settings
- Use faster storage

### Logging and Debugging

#### 1. Enable Debug Logging

```bash
# Set debug level
export LOG_LEVEL=DEBUG

# Run with debug output
python src/main.py --debug
```

#### 2. View Logs

```bash
# View system logs
tail -f logs/tedd.log

# View hardware logs
tail -f logs/hardware.log

# View navigation logs
tail -f logs/navigation.log
```

#### 3. Performance Monitoring

```bash
# Monitor CPU usage
htop

# Monitor memory usage
free -h

# Monitor disk usage
df -h

# Monitor network
iftop
```

## Support

For additional support and troubleshooting:

1. Check the [FAQ](FAQ.md)
2. Review the [Troubleshooting Guide](TROUBLESHOOTING.md)
3. Submit issues on [GitHub Issues](https://github.com/your-username/TEDD/issues)
4. Join the [Discord Community](https://discord.gg/tedd)
5. Read the [Documentation](README.md)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
