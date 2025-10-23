"""
Mission planning system for TEDD drone.

This module provides comprehensive mission planning capabilities
including waypoint generation, mission optimization, and
mission validation.
"""

import numpy as np
import time
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
from enum import Enum
from loguru import logger

from autonomous_navigator import Mission, Waypoint, MissionStatus, NavigationMode


class MissionType(Enum):
    """Mission type enumeration."""
    DELIVERY = "delivery"
    SURVEILLANCE = "surveillance"
    SEARCH_RESCUE = "search_rescue"
    MAPPING = "mapping"
    INSPECTION = "inspection"
    PATROL = "patrol"


class MissionPriority(Enum):
    """Mission priority enumeration."""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4
    EMERGENCY = 5


@dataclass
class MissionConstraints:
    """Mission constraints structure."""
    max_altitude: float
    min_altitude: float
    max_speed: float
    min_speed: float
    max_distance: float
    max_flight_time: float
    weather_conditions: List[str]
    no_fly_zones: List[Tuple[np.ndarray, float]]  # (center, radius)
    restricted_areas: List[Tuple[np.ndarray, np.ndarray]]  # (min_corner, max_corner)


@dataclass
class MissionRequest:
    """Mission request structure."""
    id: str
    type: MissionType
    priority: MissionPriority
    start_position: np.ndarray
    target_positions: List[np.ndarray]
    constraints: MissionConstraints
    required_actions: List[str]
    deadline: Optional[float]
    description: str


class MissionPlanner:
    """
    Advanced mission planning system for TEDD drone.
    
    Provides comprehensive mission planning capabilities including
    waypoint generation, mission optimization, and constraint handling.
    """
    
    def __init__(self):
        """Initialize the mission planner."""
        self.mission_templates = self._load_mission_templates()
        self.optimization_algorithms = self._setup_optimization_algorithms()
        
        logger.info("Mission planner initialized")
    
    def create_mission(self, request: MissionRequest) -> Optional[Mission]:
        """
        Create a mission from request.
        
        Args:
            request: Mission request
            
        Returns:
            Created mission or None if creation failed
        """
        logger.info(f"Creating mission: {request.id}")
        
        # Validate request
        if not self._validate_request(request):
            logger.error("Mission request validation failed")
            return None
        
        # Generate waypoints
        waypoints = self._generate_waypoints(request)
        if not waypoints:
            logger.error("Failed to generate waypoints")
            return None
        
        # Optimize mission
        optimized_waypoints = self._optimize_mission(waypoints, request)
        
        # Create mission
        mission = Mission(
            id=request.id,
            name=f"Mission_{request.id}",
            waypoints=optimized_waypoints,
            priority=request.priority.value,
            status=MissionStatus.IDLE,
            created_time=time.time(),
            start_time=None,
            end_time=None,
            max_altitude=request.constraints.max_altitude,
            max_speed=request.constraints.max_speed,
            safety_radius=10.0
        )
        
        logger.info(f"Mission created: {mission.id}")
        return mission
    
    def _validate_request(self, request: MissionRequest) -> bool:
        """Validate mission request."""
        # Check required fields
        if not request.id or not request.start_position.size or not request.target_positions:
            logger.error("Missing required fields in mission request")
            return False
        
        # Check constraints
        if request.constraints.max_altitude <= request.constraints.min_altitude:
            logger.error("Invalid altitude constraints")
            return False
        
        if request.constraints.max_speed <= request.constraints.min_speed:
            logger.error("Invalid speed constraints")
            return False
        
        # Check target positions
        for target in request.target_positions:
            if len(target) != 3:
                logger.error("Invalid target position dimensions")
                return False
        
        return True
    
    def _generate_waypoints(self, request: MissionRequest) -> List[Waypoint]:
        """Generate waypoints for mission."""
        waypoints = []
        
        # Add start waypoint
        start_waypoint = Waypoint(
            position=request.start_position,
            heading=0.0,
            altitude=request.start_position[2] if len(request.start_position) > 2 else 10.0,
            speed=request.constraints.min_speed,
            action="takeoff",
            tolerance=2.0,
            timestamp=time.time()
        )
        waypoints.append(start_waypoint)
        
        # Generate waypoints based on mission type
        if request.type == MissionType.DELIVERY:
            waypoints.extend(self._generate_delivery_waypoints(request))
        elif request.type == MissionType.SURVEILLANCE:
            waypoints.extend(self._generate_surveillance_waypoints(request))
        elif request.type == MissionType.SEARCH_RESCUE:
            waypoints.extend(self._generate_search_rescue_waypoints(request))
        elif request.type == MissionType.MAPPING:
            waypoints.extend(self._generate_mapping_waypoints(request))
        elif request.type == MissionType.INSPECTION:
            waypoints.extend(self._generate_inspection_waypoints(request))
        elif request.type == MissionType.PATROL:
            waypoints.extend(self._generate_patrol_waypoints(request))
        
        # Add return waypoint
        return_waypoint = Waypoint(
            position=request.start_position,
            heading=0.0,
            altitude=request.start_position[2] if len(request.start_position) > 2 else 10.0,
            speed=request.constraints.min_speed,
            action="land",
            tolerance=2.0,
            timestamp=time.time() + len(waypoints) * 10.0
        )
        waypoints.append(return_waypoint)
        
        return waypoints
    
    def _generate_delivery_waypoints(self, request: MissionRequest) -> List[Waypoint]:
        """Generate waypoints for delivery mission."""
        waypoints = []
        
        for i, target in enumerate(request.target_positions):
            # Approach waypoint
            approach_waypoint = Waypoint(
                position=target + np.array([0, 0, 5]),  # 5m above target
                heading=0.0,
                altitude=target[2] + 5,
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
                action="deliver",
                tolerance=1.0,
                timestamp=time.time() + (i + 1) * 10.0 + 5.0
            )
            waypoints.append(delivery_waypoint)
        
        return waypoints
    
    def _generate_surveillance_waypoints(self, request: MissionRequest) -> List[Waypoint]:
        """Generate waypoints for surveillance mission."""
        waypoints = []
        
        for i, target in enumerate(request.target_positions):
            # Surveillance waypoint
            surveillance_waypoint = Waypoint(
                position=target,
                heading=0.0,
                altitude=target[2] if len(target) > 2 else 20.0,
                speed=request.constraints.min_speed,
                action="survey",
                tolerance=5.0,
                timestamp=time.time() + (i + 1) * 30.0
            )
            waypoints.append(surveillance_waypoint)
        
        return waypoints
    
    def _generate_search_rescue_waypoints(self, request: MissionRequest) -> List[Waypoint]:
        """Generate waypoints for search and rescue mission."""
        waypoints = []
        
        for i, target in enumerate(request.target_positions):
            # Search pattern waypoint
            search_waypoint = Waypoint(
                position=target,
                heading=0.0,
                altitude=target[2] if len(target) > 2 else 15.0,
                speed=request.constraints.min_speed,
                action="search",
                tolerance=10.0,
                timestamp=time.time() + (i + 1) * 60.0
            )
            waypoints.append(search_waypoint)
        
        return waypoints
    
    def _generate_mapping_waypoints(self, request: MissionRequest) -> List[Waypoint]:
        """Generate waypoints for mapping mission."""
        waypoints = []
        
        for i, target in enumerate(request.target_positions):
            # Mapping waypoint
            mapping_waypoint = Waypoint(
                position=target,
                heading=0.0,
                altitude=target[2] if len(target) > 2 else 25.0,
                speed=request.constraints.min_speed,
                action="map",
                tolerance=5.0,
                timestamp=time.time() + (i + 1) * 45.0
            )
            waypoints.append(mapping_waypoint)
        
        return waypoints
    
    def _generate_inspection_waypoints(self, request: MissionRequest) -> List[Waypoint]:
        """Generate waypoints for inspection mission."""
        waypoints = []
        
        for i, target in enumerate(request.target_positions):
            # Inspection waypoint
            inspection_waypoint = Waypoint(
                position=target,
                heading=0.0,
                altitude=target[2] if len(target) > 2 else 10.0,
                speed=request.constraints.min_speed,
                action="inspect",
                tolerance=2.0,
                timestamp=time.time() + (i + 1) * 20.0
            )
            waypoints.append(inspection_waypoint)
        
        return waypoints
    
    def _generate_patrol_waypoints(self, request: MissionRequest) -> List[Waypoint]:
        """Generate waypoints for patrol mission."""
        waypoints = []
        
        # Create patrol pattern
        patrol_points = self._create_patrol_pattern(request.target_positions)
        
        for i, point in enumerate(patrol_points):
            patrol_waypoint = Waypoint(
                position=point,
                heading=0.0,
                altitude=point[2] if len(point) > 2 else 15.0,
                speed=request.constraints.min_speed,
                action="patrol",
                tolerance=5.0,
                timestamp=time.time() + i * 15.0
            )
            waypoints.append(patrol_waypoint)
        
        return waypoints
    
    def _create_patrol_pattern(self, targets: List[np.ndarray]) -> List[np.ndarray]:
        """Create patrol pattern from targets."""
        if len(targets) < 2:
            return targets
        
        # Create a simple patrol pattern connecting targets
        patrol_points = []
        
        for i in range(len(targets)):
            patrol_points.append(targets[i])
            
            # Add intermediate points for smoother patrol
            if i < len(targets) - 1):
                next_target = targets[i + 1]
                current_target = targets[i]
                
                # Add intermediate points
                for j in range(1, 4):  # 3 intermediate points
                    intermediate = current_target + (next_target - current_target) * (j / 4)
                    patrol_points.append(intermediate)
        
        return patrol_points
    
    def _optimize_mission(self, waypoints: List[Waypoint], request: MissionRequest) -> List[Waypoint]:
        """Optimize mission waypoints."""
        # Apply optimization algorithms
        optimized_waypoints = waypoints.copy()
        
        # Optimize for distance
        optimized_waypoints = self._optimize_distance(optimized_waypoints)
        
        # Optimize for time
        optimized_waypoints = self._optimize_time(optimized_waypoints, request)
        
        # Optimize for energy
        optimized_waypoints = self._optimize_energy(optimized_waypoints, request)
        
        return optimized_waypoints
    
    def _optimize_distance(self, waypoints: List[Waypoint]) -> List[Waypoint]:
        """Optimize waypoints for minimum distance."""
        # Simplified distance optimization
        # In practice, use TSP or similar algorithms
        
        optimized = waypoints.copy()
        
        # Sort waypoints by distance from start
        start = optimized[0].position
        optimized[1:-1] = sorted(optimized[1:-1], 
                               key=lambda wp: np.linalg.norm(wp.position - start))
        
        return optimized
    
    def _optimize_time(self, waypoints: List[Waypoint], request: MissionRequest) -> List[Waypoint]:
        """Optimize waypoints for minimum time."""
        # Adjust speeds based on distance and constraints
        for waypoint in waypoints:
            # Calculate optimal speed based on distance to next waypoint
            # This is simplified - in practice, use more sophisticated algorithms
            if waypoint.speed < request.constraints.max_speed:
                waypoint.speed = min(waypoint.speed * 1.2, request.constraints.max_speed)
        
        return waypoints
    
    def _optimize_energy(self, waypoints: List[Waypoint], request: MissionRequest) -> List[Waypoint]:
        """Optimize waypoints for energy efficiency."""
        # Adjust altitudes and speeds for energy efficiency
        for waypoint in waypoints:
            # Prefer lower altitudes for energy efficiency
            if waypoint.altitude > request.constraints.min_altitude + 5:
                waypoint.altitude = max(waypoint.altitude - 2, request.constraints.min_altitude)
            
            # Prefer moderate speeds for energy efficiency
            if waypoint.speed > request.constraints.min_speed * 1.5:
                waypoint.speed = max(waypoint.speed * 0.9, request.constraints.min_speed)
        
        return waypoints
    
    def _load_mission_templates(self) -> Dict[str, Any]:
        """Load mission templates."""
        templates = {
            'delivery': {
                'default_altitude': 20.0,
                'default_speed': 5.0,
                'hover_time': 5.0
            },
            'surveillance': {
                'default_altitude': 30.0,
                'default_speed': 3.0,
                'hover_time': 30.0
            },
            'search_rescue': {
                'default_altitude': 15.0,
                'default_speed': 4.0,
                'hover_time': 60.0
            },
            'mapping': {
                'default_altitude': 25.0,
                'default_speed': 3.0,
                'hover_time': 45.0
            },
            'inspection': {
                'default_altitude': 10.0,
                'default_speed': 2.0,
                'hover_time': 20.0
            },
            'patrol': {
                'default_altitude': 15.0,
                'default_speed': 4.0,
                'hover_time': 15.0
            }
        }
        
        return templates
    
    def _setup_optimization_algorithms(self) -> Dict[str, Any]:
        """Setup optimization algorithms."""
        algorithms = {
            'distance': self._optimize_distance,
            'time': self._optimize_time,
            'energy': self._optimize_energy
        }
        
        return algorithms
    
    def create_delivery_mission(self, 
                               start_position: np.ndarray,
                               delivery_positions: List[np.ndarray],
                               constraints: MissionConstraints) -> Mission:
        """Create a delivery mission."""
        request = MissionRequest(
            id=f"delivery_{int(time.time())}",
            type=MissionType.DELIVERY,
            priority=MissionPriority.MEDIUM,
            start_position=start_position,
            target_positions=delivery_positions,
            constraints=constraints,
            required_actions=["deliver"],
            deadline=None,
            description="Delivery mission"
        )
        
        return self.create_mission(request)
    
    def create_surveillance_mission(self,
                                  start_position: np.ndarray,
                                  surveillance_positions: List[np.ndarray],
                                  constraints: MissionConstraints) -> Mission:
        """Create a surveillance mission."""
        request = MissionRequest(
            id=f"surveillance_{int(time.time())}",
            type=MissionType.SURVEILLANCE,
            priority=MissionPriority.HIGH,
            start_position=start_position,
            target_positions=surveillance_positions,
            constraints=constraints,
            required_actions=["survey"],
            deadline=None,
            description="Surveillance mission"
        )
        
        return self.create_mission(request)
    
    def create_search_rescue_mission(self,
                                    start_position: np.ndarray,
                                    search_positions: List[np.ndarray],
                                    constraints: MissionConstraints) -> Mission:
        """Create a search and rescue mission."""
        request = MissionRequest(
            id=f"search_rescue_{int(time.time())}",
            type=MissionType.SEARCH_RESCUE,
            priority=MissionPriority.CRITICAL,
            start_position=start_position,
            target_positions=search_positions,
            constraints=constraints,
            required_actions=["search"],
            deadline=None,
            description="Search and rescue mission"
        )
        
        return self.create_mission(request)
    
    def validate_mission(self, mission: Mission) -> bool:
        """Validate mission parameters."""
        # Check waypoints
        if not mission.waypoints:
            logger.error("Mission has no waypoints")
            return False
        
        # Check altitude limits
        for waypoint in mission.waypoints:
            if waypoint.altitude > mission.max_altitude:
                logger.error(f"Waypoint altitude {waypoint.altitude} exceeds max altitude {mission.max_altitude}")
                return False
        
        # Check speed limits
        for waypoint in mission.waypoints:
            if waypoint.speed > mission.max_speed:
                logger.error(f"Waypoint speed {waypoint.speed} exceeds max speed {mission.max_speed}")
                return False
        
        return True
    
    def estimate_mission_duration(self, mission: Mission) -> float:
        """Estimate mission duration."""
        total_time = 0.0
        
        for i, waypoint in enumerate(mission.waypoints):
            if i > 0:
                # Calculate flight time to waypoint
                prev_waypoint = mission.waypoints[i - 1]
                distance = np.linalg.norm(waypoint.position - prev_waypoint.position)
                flight_time = distance / waypoint.speed
                total_time += flight_time
            
            # Add action time
            if waypoint.action == "hover":
                total_time += 5.0
            elif waypoint.action == "survey":
                total_time += 30.0
            elif waypoint.action == "search":
                total_time += 60.0
            elif waypoint.action == "map":
                total_time += 45.0
            elif waypoint.action == "inspect":
                total_time += 20.0
            elif waypoint.action == "patrol":
                total_time += 15.0
        
        return total_time
    
    def estimate_mission_distance(self, mission: Mission) -> float:
        """Estimate mission distance."""
        total_distance = 0.0
        
        for i in range(1, len(mission.waypoints)):
            prev_waypoint = mission.waypoints[i - 1]
            current_waypoint = mission.waypoints[i]
            distance = np.linalg.norm(current_waypoint.position - prev_waypoint.position)
            total_distance += distance
        
        return total_distance
