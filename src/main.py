"""
Main entry point for TEDD (Targeted Express Delivery Drone) system.

This script provides a unified interface for running the complete TEDD system
including obstacle avoidance, reinforcement learning, simulation, and hardware integration.
"""

import argparse
import sys
import time
import signal
from typing import Dict, Any, Optional
from loguru import logger

# Import TEDD components
from obstacle_avoidance import ObstacleDetector, NavigationController
from reinforcement_learning import DroneNavigationEnv, DroneAgent
from simulation import TEDDGazeboSimulator, TEDDSimulationRunner
from hardware import RaspberryPiController, FlightController
from navigation import AutonomousNavigator, MissionPlanner
from navigation.mission_planner import MissionRequest, MissionType, MissionPriority, MissionConstraints


class TEDDSystem:
    """
    Main TEDD system coordinator.
    
    Integrates all components including obstacle avoidance, reinforcement learning,
    simulation, hardware integration, and navigation systems.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the TEDD system.
        
        Args:
            config: System configuration dictionary
        """
        self.config = config
        self.running = False
        
        # Initialize components
        self.obstacle_detector = None
        self.navigation_controller = None
        self.flight_controller = None
        self.navigator = None
        self.mission_planner = None
        self.simulation_runner = None
        self.rl_agent = None
        
        # System state
        self.mode = "simulation"  # simulation, hardware, hybrid
        self.mission_active = False
        self.current_mission = None
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        logger.info("TEDD system initialized")
    
    def initialize_components(self):
        """Initialize all system components."""
        try:
            # Initialize obstacle avoidance
            self.obstacle_detector = ObstacleDetector(
                camera_resolution=tuple(self.config.get('camera_resolution', [640, 480]))
            )
            self.navigation_controller = NavigationController(
                max_speed=self.config.get('max_speed', 5.0),
                safety_distance=self.config.get('safety_distance', 2.0)
            )
            
            # Initialize hardware (if not in simulation mode)
            if self.mode in ["hardware", "hybrid"]:
                self._initialize_hardware()
            
            # Initialize simulation (if in simulation mode)
            if self.mode in ["simulation", "hybrid"]:
                self._initialize_simulation()
            
            # Initialize navigation
            self._initialize_navigation()
            
            # Initialize RL agent (if available)
            if self.config.get('rl_model_path'):
                self._initialize_rl_agent()
            
            logger.info("All components initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize components: {e}")
            raise
    
    def _initialize_hardware(self):
        """Initialize hardware components."""
        try:
            # Initialize Raspberry Pi controller
            self.hardware_controller = RaspberryPiController(
                camera_resolution=tuple(self.config.get('camera_resolution', [640, 480])),
                camera_fps=self.config.get('camera_fps', 30),
                sensor_update_rate=self.config.get('sensor_update_rate', 100.0)
            )
            
            # Initialize flight controller
            self.flight_controller = FlightController(self.hardware_controller)
            
            # Start hardware
            self.hardware_controller.start_sensors()
            self.hardware_controller.start_camera()
            
            logger.info("Hardware components initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize hardware: {e}")
            raise
    
    def _initialize_simulation(self):
        """Initialize simulation components."""
        try:
            # Initialize Gazebo simulator
            self.gazebo_simulator = TEDDGazeboSimulator()
            
            # Initialize simulation runner
            self.simulation_runner = TEDDSimulationRunner()
            
            # Load RL agent if available
            if self.config.get('rl_model_path'):
                self.simulation_runner.load_rl_agent(
                    self.config['rl_model_path'],
                    self.config.get('rl_algorithm', 'PPO')
                )
            
            logger.info("Simulation components initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize simulation: {e}")
            raise
    
    def _initialize_navigation(self):
        """Initialize navigation components."""
        try:
            # Initialize mission planner
            self.mission_planner = MissionPlanner()
            
            # Initialize autonomous navigator
            if self.mode in ["hardware", "hybrid"]:
                self.navigator = AutonomousNavigator(
                    self.obstacle_detector,
                    self.navigation_controller,
                    self.flight_controller
                )
            else:
                # Use simulation components for navigation
                self.navigator = AutonomousNavigator(
                    self.obstacle_detector,
                    self.navigation_controller,
                    None  # No flight controller in simulation mode
                )
            
            logger.info("Navigation components initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize navigation: {e}")
            raise
    
    def _initialize_rl_agent(self):
        """Initialize reinforcement learning agent."""
        try:
            # Create RL environment
            env = DroneNavigationEnv(
                world_size=tuple(self.config.get('world_size', [100, 100, 50])),
                max_speed=self.config.get('max_speed', 10.0),
                obstacle_density=self.config.get('obstacle_density', 0.1)
            )
            
            # Create RL agent
            self.rl_agent = DroneAgent(
                algorithm=self.config.get('rl_algorithm', 'PPO'),
                env=env
            )
            
            # Load pre-trained model
            self.rl_agent.load_model(self.config['rl_model_path'])
            
            logger.info("RL agent initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize RL agent: {e}")
            raise
    
    def start_system(self):
        """Start the TEDD system."""
        try:
            self.running = True
            logger.info("Starting TEDD system...")
            
            # Start main system loop
            self._main_loop()
            
        except Exception as e:
            logger.error(f"System error: {e}")
            raise
        finally:
            self.stop_system()
    
    def _main_loop(self):
        """Main system loop."""
        while self.running:
            try:
                # Update system state
                self._update_system_state()
                
                # Execute navigation step
                if self.navigator and self.mission_active:
                    self.navigator.execute_navigation_step()
                
                # Update simulation (if running)
                if self.simulation_runner and self.mode in ["simulation", "hybrid"]:
                    self._update_simulation()
                
                # Sleep for a short time
                time.sleep(0.1)
                
            except KeyboardInterrupt:
                logger.info("System interrupted by user")
                break
            except Exception as e:
                logger.error(f"Main loop error: {e}")
                time.sleep(1.0)
    
    def _update_system_state(self):
        """Update system state."""
        # Update navigation state
        if self.navigator:
            state = self.navigator.get_navigation_state()
            
            # Check for mission completion
            if state.mission_status.value == "completed":
                self.mission_active = False
                self.current_mission = None
                logger.info("Mission completed")
    
    def _update_simulation(self):
        """Update simulation state."""
        # This would update the simulation environment
        # In practice, this would be handled by ROS2
        pass
    
    def create_mission(self, mission_type: str, targets: list, constraints: dict) -> bool:
        """
        Create a new mission.
        
        Args:
            mission_type: Type of mission (delivery, surveillance, search_rescue, etc.)
            targets: List of target positions
            constraints: Mission constraints
            
        Returns:
            True if mission created successfully
        """
        try:
            if not self.mission_planner:
                logger.error("Mission planner not initialized")
                return False
            
            # Create mission constraints
            mission_constraints = MissionConstraints(
                max_altitude=constraints.get('max_altitude', 50.0),
                min_altitude=constraints.get('min_altitude', 5.0),
                max_speed=constraints.get('max_speed', 10.0),
                min_speed=constraints.get('min_speed', 2.0),
                max_distance=constraints.get('max_distance', 1000.0),
                max_flight_time=constraints.get('max_flight_time', 3600.0),
                weather_conditions=constraints.get('weather_conditions', ["clear"]),
                no_fly_zones=constraints.get('no_fly_zones', []),
                restricted_areas=constraints.get('restricted_areas', [])
            )
            
            # Create mission request
            request = MissionRequest(
                id=f"{mission_type}_{int(time.time())}",
                type=getattr(MissionType, mission_type.upper()),
                priority=MissionPriority.MEDIUM,
                start_position=constraints.get('start_position', [0, 0, 0]),
                target_positions=targets,
                constraints=mission_constraints,
                required_actions=constraints.get('required_actions', []),
                deadline=constraints.get('deadline'),
                description=f"{mission_type} mission"
            )
            
            # Create mission
            mission = self.mission_planner.create_mission(request)
            
            if mission:
                self.current_mission = mission
                logger.info(f"Mission created: {mission.id}")
                return True
            else:
                logger.error("Failed to create mission")
                return False
                
        except Exception as e:
            logger.error(f"Failed to create mission: {e}")
            return False
    
    def start_mission(self) -> bool:
        """
        Start the current mission.
        
        Returns:
            True if mission started successfully
        """
        try:
            if not self.current_mission:
                logger.error("No mission to start")
                return False
            
            if not self.navigator:
                logger.error("Navigator not initialized")
                return False
            
            # Start mission
            if self.navigator.start_mission(self.current_mission):
                self.mission_active = True
                logger.info(f"Mission started: {self.current_mission.id}")
                return True
            else:
                logger.error("Failed to start mission")
                return False
                
        except Exception as e:
            logger.error(f"Failed to start mission: {e}")
            return False
    
    def pause_mission(self):
        """Pause the current mission."""
        if self.navigator and self.mission_active:
            self.navigator.pause_mission()
            logger.info("Mission paused")
    
    def resume_mission(self):
        """Resume the paused mission."""
        if self.navigator and self.mission_active:
            self.navigator.resume_mission()
            logger.info("Mission resumed")
    
    def cancel_mission(self):
        """Cancel the current mission."""
        if self.navigator and self.mission_active:
            self.navigator.cancel_mission()
            self.mission_active = False
            self.current_mission = None
            logger.info("Mission cancelled")
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get system status."""
        status = {
            'running': self.running,
            'mode': self.mode,
            'mission_active': self.mission_active,
            'current_mission': self.current_mission.id if self.current_mission else None,
            'components': {
                'obstacle_detector': self.obstacle_detector is not None,
                'navigation_controller': self.navigation_controller is not None,
                'flight_controller': self.flight_controller is not None,
                'navigator': self.navigator is not None,
                'mission_planner': self.mission_planner is not None,
                'simulation_runner': self.simulation_runner is not None,
                'rl_agent': self.rl_agent is not None
            }
        }
        
        # Add navigation state if available
        if self.navigator:
            nav_state = self.navigator.get_navigation_state()
            status['navigation'] = {
                'mode': nav_state.navigation_mode.value,
                'mission_status': nav_state.mission_status.value,
                'position': nav_state.current_position.tolist(),
                'target_position': nav_state.target_position.tolist(),
                'battery_level': nav_state.battery_level,
                'signal_strength': nav_state.signal_strength
            }
        
        return status
    
    def stop_system(self):
        """Stop the TEDD system."""
        try:
            self.running = False
            
            # Stop mission if active
            if self.mission_active:
                self.cancel_mission()
            
            # Stop hardware
            if hasattr(self, 'hardware_controller'):
                self.hardware_controller.stop()
            
            # Stop simulation
            if self.simulation_runner:
                self.simulation_runner.stop_simulation()
            
            logger.info("TEDD system stopped")
            
        except Exception as e:
            logger.error(f"Error stopping system: {e}")
    
    def _signal_handler(self, signum, frame):
        """Handle system signals."""
        logger.info(f"Received signal {signum}")
        self.stop_system()
        sys.exit(0)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='TEDD - Targeted Express Delivery Drone')
    parser.add_argument('--mode', choices=['simulation', 'hardware', 'hybrid'], 
                       default='simulation', help='System mode')
    parser.add_argument('--config', type=str, default='config/system_config.yaml',
                       help='Configuration file path')
    parser.add_argument('--mission', type=str, help='Mission type to execute')
    parser.add_argument('--targets', nargs='+', type=float, help='Target positions')
    parser.add_argument('--rl-model', type=str, help='RL model path')
    parser.add_argument('--rl-algorithm', choices=['PPO', 'SAC', 'TD3'], 
                       default='PPO', help='RL algorithm')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    args = parser.parse_args()
    
    # Configure logging
    log_level = "DEBUG" if args.debug else "INFO"
    logger.remove()
    logger.add(sys.stderr, level=log_level)
    logger.add("logs/tedd_system.log", rotation="1 day", retention="7 days", level=log_level)
    
    # Load configuration
    config = {
        'camera_resolution': [640, 480],
        'camera_fps': 30,
        'sensor_update_rate': 100.0,
        'max_speed': 10.0,
        'safety_distance': 2.0,
        'world_size': [100, 100, 50],
        'obstacle_density': 0.1,
        'rl_algorithm': args.rl_algorithm
    }
    
    if args.rl_model:
        config['rl_model_path'] = args.rl_model
    
    # Create TEDD system
    tedd_system = TEDDSystem(config)
    tedd_system.mode = args.mode
    
    try:
        # Initialize components
        tedd_system.initialize_components()
        
        # Create mission if specified
        if args.mission and args.targets:
            targets = []
            for i in range(0, len(args.targets), 3):
                if i + 2 < len(args.targets):
                    targets.append([args.targets[i], args.targets[i+1], args.targets[i+2]])
            
            constraints = {
                'start_position': [0, 0, 0],
                'max_altitude': 50.0,
                'min_altitude': 5.0,
                'max_speed': 10.0,
                'min_speed': 2.0,
                'max_distance': 1000.0,
                'max_flight_time': 3600.0,
                'weather_conditions': ["clear"],
                'no_fly_zones': [],
                'restricted_areas': []
            }
            
            if tedd_system.create_mission(args.mission, targets, constraints):
                logger.info(f"Mission created: {args.mission}")
                
                # Start mission
                if tedd_system.start_mission():
                    logger.info("Mission started")
                else:
                    logger.error("Failed to start mission")
            else:
                logger.error("Failed to create mission")
        
        # Start system
        tedd_system.start_system()
        
    except KeyboardInterrupt:
        logger.info("System interrupted by user")
    except Exception as e:
        logger.error(f"System error: {e}")
        sys.exit(1)
    finally:
        tedd_system.stop_system()


if __name__ == "__main__":
    main()
