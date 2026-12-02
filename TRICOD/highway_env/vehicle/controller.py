from typing import List, Tuple, Union, Optional
import numpy as np
import copy
from TRICOD.highway_env import utils
from TRICOD.highway_env.road.road import Road, LaneIndex, Route
from TRICOD.highway_env.utils import Vector
from TRICOD.highway_env.vehicle.kinematics import Vehicle


class ControlledVehicle(Vehicle):
    target_speed: float
    TAU_ACC = 0.6
    TAU_HEADING = 0.2
    TAU_LATERAL = 0.6
    TAU_PURSUIT = 0.5 * TAU_HEADING
    KP_A = 1 / TAU_ACC
    KP_HEADING = 1 / TAU_HEADING
    KP_LATERAL = 1 / TAU_LATERAL
    MAX_STEERING_ANGLE = np.pi / 3
    DELTA_SPEED = 0.5
    LENGTH = 5.0
    WIDTH = 2.0

    def __init__(self,
                 road: Road,
                 position: Vector,
                 heading: float = 0,
                 speed: float = 0,
                 target_lane_index: LaneIndex = None,
                 target_speed: float = None,
                 route: Route = None):
        super().__init__(road, position, heading, speed)
        self.target_lane_index = target_lane_index or self.lane_index
        self.target_speed = self.speed if target_speed is None else target_speed
        self.route = route

    @classmethod
    def create_from(cls, vehicle: 'ControlledVehicle') -> 'ControlledVehicle':
        v = cls(vehicle.road,
                vehicle.position,
                heading=vehicle.heading,
                speed=vehicle.speed,
                target_lane_index=vehicle.target_lane_index,
                target_speed=vehicle.target_speed,
                route=vehicle.route)
        return v

    def plan_route_to(self, destination: str) -> 'ControlledVehicle':
        try:
            path = self.road.network.shortest_path(self.lane_index[1], destination)
        except KeyError:
            path = []
        if path:
            self.route = [self.lane_index] + [(path[i], path[i + 1], None)
                                              for i in range(len(path) - 1)]
        else:
            self.route = [self.lane_index]
        return self

    def act(self, action1: Union[dict, str] = None) -> None:
        self.follow_road()
        if action1 == 'FASTER':
            self.target_speed += self.DELTA_SPEED
        elif action1 == 'SLOWER':
            self.target_speed -= self.DELTA_SPEED
        elif action1 == 'LANE_RIGHT':
            _from, _to, _id = self.target_lane_index
            target_lane_index = (_from, _to,
                                 np.clip(_id + 1, 0,
                                         len(self.road.network.graph[_from][_to]) - 1))
            if self.road.network.get_lane(target_lane_index).is_reachable_from(self.position):
                self.target_lane_index = target_lane_index
        elif action1 == 'LANE_LEFT':
            _from, _to, _id = self.target_lane_index
            target_lane_index = (_from, _to,
                                 np.clip(_id - 1, 0,
                                         len(self.road.network.graph[_from][_to]) - 1))
            if self.road.network.get_lane(target_lane_index).is_reachable_from(self.position):
                self.target_lane_index = target_lane_index
        action = {
            'steering': self.steering_control(self.target_lane_index),
            'acceleration': self.speed_control(self.target_speed)
        }
        action['steering'] = np.clip(action['steering'], -self.MAX_STEERING_ANGLE,
                                     self.MAX_STEERING_ANGLE)
        super().act(action)

    def follow_road(self) -> None:
        if self.road.network.get_lane(self.target_lane_index).after_end(self.position):
            self.target_lane_index = self.road.network.next_lane(self.target_lane_index,
                                                                 route=self.route,
                                                                 position=self.position,
                                                                 np_random=self.road.np_random)

    def steering_control(self, target_lane_index: LaneIndex) -> float:
        target_lane = self.road.network.get_lane(target_lane_index)
        lane_coords = target_lane.local_coordinates(self.position)
        lane_next_coords = lane_coords[0] + self.speed * self.TAU_PURSUIT
        lane_future_heading = target_lane.heading_at(lane_next_coords)
        lateral_speed_command = -self.KP_LATERAL * lane_coords[1]
        heading_command = np.arcsin(
            np.clip(lateral_speed_command / utils.not_zero(self.speed), -1, 1))
        heading_ref = lane_future_heading + np.clip(heading_command, -np.pi / 4, np.pi / 4)
        heading_rate_command = self.KP_HEADING * utils.wrap_to_pi(heading_ref - self.heading)
        slip_angle = np.arcsin(
            np.clip(self.WHEELBASE / utils.not_zero(self.speed) * heading_rate_command, -1, 1))
        steering_angle = np.arctan(2 * np.tan(slip_angle))
        steering_angle = np.clip(steering_angle, -self.MAX_STEERING_ANGLE, self.MAX_STEERING_ANGLE)
        return float(steering_angle)

    def speed_control(self, target_speed: float) -> float:
        return self.KP_A * (target_speed - self.speed)

    def get_routes_at_intersection(self) -> List[Route]:
        if not self.route:
            return []
        for index in range(min(len(self.route), 3)):
            try:
                next_destinations = self.road.network.graph[self.route[index][1]]
            except KeyError:
                continue
            if len(next_destinations) >= 2:
                break
        else:
            return [self.route]
        next_destinations_from = list(next_destinations.keys())
        routes = [
            self.route[0:index + 1] + [(self.route[index][1], destination, self.route[index][2])]
            for destination in next_destinations_from
        ]
        return routes

    def set_route_at_intersection(self, _to: int) -> None:
        routes = self.get_routes_at_intersection()
        if routes:
            if _to == 'random':
                _to = self.road.np_random.integers(len(routes))
            self.route = routes[_to % len(routes)]

    def predict_trajectory_constant_speed(
            self, times: np.ndarray) -> Tuple[List[np.ndarray], List[float]]:
        coordinates = self.lane.local_coordinates(self.position)
        route = self.route or [self.lane_index]
        pos_heads = [
            self.road.network.position_heading_along_route(route, coordinates[0] + self.speed * t,
                                                           0, self.lane_index) for t in times
        ]
        return tuple(zip(*pos_heads))


class MDPVehicle(ControlledVehicle):
    DEFAULT_TARGET_SPEEDS = np.linspace(20.0, 30.0, 3)
    SPEED_COUNT: int = 5

    def __init__(self,
                 road: Road,
                 position: List[float],
                 heading: float = 0,
                 speed: float = 0,
                 target_lane_index: Optional[LaneIndex] = None,
                 target_speed: Optional[float] = None,
                 target_speeds: Optional[Vector] = None,
                 route: Optional[Route] = None) -> None:
        super().__init__(road, position, heading, speed, target_lane_index, target_speed, route)
        self.target_speeds = np.array(
            target_speeds) if target_speeds is not None else self.DEFAULT_TARGET_SPEEDS
        self.speed_index = self.speed_to_index(self.target_speed)
        self.target_speed = self.index_to_speed(self.speed_index)

    def act(self, action=None):
        if action == 'FASTER':
            self.speed_index = self.speed_to_index(self.speed) + 1
        elif action == 'SLOWER':
            self.speed_index = self.speed_to_index(self.speed) - 1
        else:
            super().act(action)
            return
        self.speed_index = int(np.clip(self.speed_index, 0, len(self.target_speeds) - 1))
        self.target_speed = self.index_to_speed(self.speed_index)
        super().act()

    def index_to_speed(self, index: int) -> float:
        return self.target_speeds[index]

    def speed_to_index(self, speed: float) -> int:
        x = (speed - self.target_speeds[0]) / (self.target_speeds[-1] - self.target_speeds[0])
        return np.int64(
            np.clip(np.round(x * (self.target_speeds.size - 1)), 0, self.target_speeds.size - 1))

    @classmethod
    def speed_to_index_default(cls, speed: float) -> int:
        x = (speed - cls.DEFAULT_TARGET_SPEEDS[0]) / (cls.DEFAULT_TARGET_SPEEDS[-1] -
                                                      cls.DEFAULT_TARGET_SPEEDS[0])
        return np.int64(
            np.clip(np.round(x * (cls.DEFAULT_TARGET_SPEEDS.size - 1)), 0,
                    cls.DEFAULT_TARGET_SPEEDS.size - 1))

    @classmethod
    def get_speed_index(cls, vehicle: Vehicle) -> int:
        return getattr(vehicle, 'speed_index', cls.speed_to_index_default(vehicle.speed))

    def predict_trajectory(self, actions: List, action_duration: float, trajectory_timestep: float,
                           dt: float) -> List[ControlledVehicle]:
        states = []
        v = copy.deepcopy(self)
        t = 0
        for action in actions:
            v.act(action)
            for _ in range(int(action_duration / dt)):
                t += 1
                v.act()
                v.step(dt)
                if t % int(trajectory_timestep / dt) == 0:
                    states.append(copy.deepcopy(v))
        return states
