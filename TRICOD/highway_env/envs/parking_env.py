from abc import abstractmethod
from typing import Optional
from gymnasium import Env
import numpy as np
from TRICOD.highway_env.envs.common.abstract import AbstractEnv
from TRICOD.highway_env.envs.common.observation import MultiAgentObservation, observation_factory
from TRICOD.highway_env.road.lane import StraightLane, LineType
from TRICOD.highway_env.road.road import Road, RoadNetwork
from TRICOD.highway_env.vehicle.graphics import VehicleGraphics
from TRICOD.highway_env.vehicle.kinematics import Vehicle
from TRICOD.highway_env.vehicle.objects import Landmark, Obstacle


class GoalEnv(Env):

    @abstractmethod
    def compute_reward(self, achieved_goal: np.ndarray, desired_goal: np.ndarray,
                       info: dict) -> float:
        raise NotImplementedError


class ParkingEnv(AbstractEnv, GoalEnv):
    PARKING_OBS = {
        'observation': {
            'type': 'KinematicsGoal',
            'features': ['x', 'y', 'vx', 'vy', 'cos_h', 'sin_h'],
            'scales': [100, 100, 5, 5, 1, 1],
            'normalize': False
        }
    }

    def __init__(self, config: dict = None, render_mode: Optional[str] = None) -> None:
        super().__init__(config, render_mode)
        self.observation_type_parking = None

    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config.update({
            'observation': {
                'type': 'KinematicsGoal',
                'features': ['x', 'y', 'vx', 'vy', 'cos_h', 'sin_h'],
                'scales': [100, 100, 5, 5, 1, 1],
                'normalize': False
            },
            'action': {
                'type': 'ContinuousAction'
            },
            'reward_weights': [1, 0.3, 0, 0, 0.02, 0.02],
            'success_goal_reward': 0.12,
            'collision_reward': -5,
            'steering_range': np.deg2rad(45),
            'simulation_frequency': 15,
            'policy_frequency': 5,
            'duration': 100,
            'screen_width': 600,
            'screen_height': 300,
            'centering_position': [0.5, 0.5],
            'scaling': 7,
            'controlled_vehicles': 1,
            'vehicles_count': 0,
            'add_walls': True
        })
        return config

    def define_spaces(self) -> None:
        super().define_spaces()
        self.observation_type_parking = observation_factory(self, self.PARKING_OBS['observation'])

    def _info(self, obs, action) -> dict:
        info = super(ParkingEnv, self)._info(obs, action)
        if isinstance(self.observation_type, MultiAgentObservation):
            success = tuple((self._is_success(agent_obs['achieved_goal'], agent_obs['desired_goal'])
                             for agent_obs in obs))
        else:
            obs = self.observation_type_parking.observe()
            success = self._is_success(obs['achieved_goal'], obs['desired_goal'])
        info.update({'is_success': success})
        return info

    def _reset(self):
        self._create_road()
        self._create_vehicles()

    def _create_road(self, spots: int = 14) -> None:
        net = RoadNetwork()
        width = 4.0
        lt = (LineType.CONTINUOUS, LineType.CONTINUOUS)
        x_offset = 0
        y_offset = 10
        length = 8
        for k in range(spots):
            x = (k + 1 - spots // 2) * (width + x_offset) - width / 2
            net.add_lane(
                'a', 'b',
                StraightLane([x, y_offset], [x, y_offset + length], width=width, line_types=lt))
            net.add_lane(
                'b', 'c',
                StraightLane([x, -y_offset], [x, -y_offset - length], width=width, line_types=lt))
        self.road = Road(network=net,
                         np_random=self.np_random,
                         record_history=self.config['show_trajectories'])

    def _create_vehicles(self) -> None:
        empty_spots = list(self.road.network.lanes_dict().keys())
        self.controlled_vehicles = []
        for i in range(self.config['controlled_vehicles']):
            vehicle = self.action_type.vehicle_class(self.road, [i * 20, 0],
                                                     2 * np.pi * self.np_random.uniform(), 0)
            vehicle.color = VehicleGraphics.EGO_COLOR
            self.road.vehicles.append(vehicle)
            self.controlled_vehicles.append(vehicle)
            empty_spots.remove(vehicle.lane_index)
        lane_index = empty_spots[self.np_random.choice(np.arange(len(empty_spots)))]
        lane = self.road.network.get_lane(lane_index)
        self.goal = Landmark(self.road, lane.position(lane.length / 2, 0), heading=lane.heading)
        self.road.objects.append(self.goal)
        empty_spots.remove(lane_index)
        for i in range(self.config['vehicles_count']):
            if not empty_spots:
                continue
            lane_index = empty_spots[self.np_random.choice(np.arange(len(empty_spots)))]
            v = Vehicle.make_on_lane(self.road, lane_index, 4, speed=0)
            self.road.vehicles.append(v)
            empty_spots.remove(lane_index)
        if self.config['add_walls']:
            width, height = (70, 42)
            for y in [-height / 2, height / 2]:
                obstacle = Obstacle(self.road, [0, y])
                obstacle.LENGTH, obstacle.WIDTH = (width, 1)
                obstacle.diagonal = np.sqrt(obstacle.LENGTH**2 + obstacle.WIDTH**2)
                self.road.objects.append(obstacle)
            for x in [-width / 2, width / 2]:
                obstacle = Obstacle(self.road, [x, 0], heading=np.pi / 2)
                obstacle.LENGTH, obstacle.WIDTH = (height, 1)
                obstacle.diagonal = np.sqrt(obstacle.LENGTH**2 + obstacle.WIDTH**2)
                self.road.objects.append(obstacle)

    def compute_reward(self,
                       achieved_goal: np.ndarray,
                       desired_goal: np.ndarray,
                       info: dict,
                       p: float = 0.5) -> float:
        return -np.power(
            np.dot(np.abs(achieved_goal - desired_goal), np.array(self.config['reward_weights'])),
            p)

    def _reward(self, action: np.ndarray) -> float:
        obs = self.observation_type_parking.observe()
        obs = obs if isinstance(obs, tuple) else (obs, )
        reward = sum((self.compute_reward(agent_obs['achieved_goal'], agent_obs['desired_goal'], {})
                      for agent_obs in obs))
        reward += self.config['collision_reward'] * sum(
            (v.crashed for v in self.controlled_vehicles))
        return reward

    def _is_success(self, achieved_goal: np.ndarray, desired_goal: np.ndarray) -> bool:
        return self.compute_reward(achieved_goal, desired_goal,
                                   {}) > -self.config['success_goal_reward']

    def _is_terminated(self) -> bool:
        crashed = any((vehicle.crashed for vehicle in self.controlled_vehicles))
        obs = self.observation_type_parking.observe()
        obs = obs if isinstance(obs, tuple) else (obs, )
        success = all((self._is_success(agent_obs['achieved_goal'], agent_obs['desired_goal'])
                       for agent_obs in obs))
        return bool(crashed or success)

    def _is_truncated(self) -> bool:
        return self.time >= self.config['duration']


class ParkingEnvActionRepeat(ParkingEnv):

    def __init__(self):
        super().__init__({'policy_frequency': 1, 'duration': 20})


class ParkingEnvParkedVehicles(ParkingEnv):

    def __init__(self):
        super().__init__({'vehicles_count': 10})
