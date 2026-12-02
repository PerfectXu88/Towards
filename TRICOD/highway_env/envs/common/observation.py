from collections import OrderedDict
from itertools import product
from typing import List, Dict, TYPE_CHECKING, Optional, Union, Tuple
from gymnasium import spaces
import numpy as np
import pandas as pd
from TRICOD.highway_env import utils
from TRICOD.highway_env.envs.common.finite_mdp import compute_ttc_grid
from TRICOD.highway_env.envs.common.graphics import EnvViewer
from TRICOD.highway_env.road.lane import AbstractLane
from TRICOD.highway_env.utils import distance_to_circle, Vector
from TRICOD.highway_env.vehicle.controller import MDPVehicle
from TRICOD.highway_env.vehicle.kinematics import Vehicle
if TYPE_CHECKING:
    from TRICOD.highway_env.envs.common.abstract import AbstractEnv


class ObservationType(object):

    def __init__(self, env: 'AbstractEnv', **kwargs) -> None:
        self.env = env
        self.__observer_vehicle = None

    def space(self) -> spaces.Space:
        raise NotImplementedError()

    def observe(self):
        raise NotImplementedError()

    @property
    def observer_vehicle(self):
        return self.__observer_vehicle or self.env.vehicle

    @observer_vehicle.setter
    def observer_vehicle(self, vehicle):
        self.__observer_vehicle = vehicle


class GrayscaleObservation(ObservationType):

    def __init__(self,
                 env: 'AbstractEnv',
                 observation_shape: Tuple[int, int],
                 stack_size: int,
                 weights: List[float],
                 scaling: Optional[float] = None,
                 centering_position: Optional[List[float]] = None,
                 **kwargs) -> None:
        super().__init__(env)
        self.observation_shape = observation_shape
        self.shape = (stack_size, ) + self.observation_shape
        self.weights = weights
        self.obs = np.zeros(self.shape, dtype=np.uint8)
        viewer_config = env.config.copy()
        viewer_config.update({
            'offscreen_rendering':
            True,
            'screen_width':
            self.observation_shape[0],
            'screen_height':
            self.observation_shape[1],
            'scaling':
            scaling or viewer_config['scaling'],
            'centering_position':
            centering_position or viewer_config['centering_position']
        })
        self.viewer = EnvViewer(env, config=viewer_config)

    def space(self) -> spaces.Space:
        return spaces.Box(shape=self.shape, low=0, high=255, dtype=np.uint8)

    def observe(self) -> np.ndarray:
        new_obs = self._render_to_grayscale()
        self.obs = np.roll(self.obs, -1, axis=0)
        self.obs[-1, :, :] = new_obs
        return self.obs

    def _render_to_grayscale(self) -> np.ndarray:
        self.viewer.observer_vehicle = self.observer_vehicle
        self.viewer.display()
        raw_rgb = self.viewer.get_image()
        raw_rgb = np.moveaxis(raw_rgb, 0, 1)
        return np.dot(raw_rgb[..., :3], self.weights).clip(0, 255).astype(np.uint8)


class TimeToCollisionObservation(ObservationType):

    def __init__(self, env: 'AbstractEnv', horizon: int = 10, **kwargs: dict) -> None:
        super().__init__(env)
        self.horizon = horizon

    def space(self) -> spaces.Space:
        try:
            return spaces.Box(shape=self.observe().shape, low=0, high=1, dtype=np.float32)
        except AttributeError:
            return spaces.Space()

    def observe(self) -> np.ndarray:
        if not self.env.road:
            return np.zeros((3, 3, int(self.horizon * self.env.config['policy_frequency'])))
        grid = compute_ttc_grid(self.env,
                                vehicle=self.observer_vehicle,
                                time_quantization=1 / self.env.config['policy_frequency'],
                                horizon=self.horizon)
        padding = np.ones(np.shape(grid))
        padded_grid = np.concatenate([padding, grid, padding], axis=1)
        obs_lanes = 3
        l0 = grid.shape[1] + self.observer_vehicle.lane_index[2] - obs_lanes // 2
        lf = grid.shape[1] + self.observer_vehicle.lane_index[2] + obs_lanes // 2
        clamped_grid = padded_grid[:, l0:lf + 1, :]
        repeats = np.ones(clamped_grid.shape[0])
        repeats[np.array([0, -1])] += clamped_grid.shape[0]
        padded_grid = np.repeat(clamped_grid, repeats.astype(int), axis=0)
        obs_speeds = 3
        v0 = grid.shape[0] + self.observer_vehicle.speed_index - obs_speeds // 2
        vf = grid.shape[0] + self.observer_vehicle.speed_index + obs_speeds // 2
        clamped_grid = padded_grid[v0:vf + 1, :, :]
        return clamped_grid.astype(np.float32)


class KinematicObservation(ObservationType):
    FEATURES: List[str] = ['presence', 'x', 'y', 'vx', 'vy']

    def __init__(self,
                 env: 'AbstractEnv',
                 features: List[str] = None,
                 vehicles_count: int = 20,
                 features_range: Dict[str, List[float]] = None,
                 absolute: bool = False,
                 order: str = 'sorted',
                 normalize: bool = True,
                 clip: bool = True,
                 see_behind: bool = True,
                 observe_intentions: bool = False,
                 include_obstacles: bool = True,
                 **kwargs: dict) -> None:
        super().__init__(env)
        self.features = features or self.FEATURES
        self.vehicles_count = vehicles_count
        self.features_range = features_range
        self.absolute = absolute
        self.order = order
        self.normalize = normalize
        self.clip = clip
        self.see_behind = see_behind
        self.observe_intentions = observe_intentions
        self.include_obstacles = include_obstacles

    def space(self) -> spaces.Space:
        return spaces.Box(shape=(self.vehicles_count, len(self.features)),
                          low=-np.inf,
                          high=np.inf,
                          dtype=np.float32)

    def normalize_obs(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.features_range:
            side_lanes = self.env.road.network.all_side_lanes(self.observer_vehicle.lane_index)
            self.features_range = {
                'x': [-10.0 * Vehicle.MAX_SPEED, 10.0 * Vehicle.MAX_SPEED],
                'y': [-100, 100],
                'vx': [-2 * Vehicle.MAX_SPEED, 2 * Vehicle.MAX_SPEED],
                'vy': [-2 * Vehicle.MAX_SPEED, 2 * Vehicle.MAX_SPEED]
            }
        for feature, f_range in self.features_range.items():
            if feature in df:
                df[feature] = utils.lmap(df[feature], [f_range[0], f_range[1]], [-1, 1])
                if self.clip:
                    df[feature] = np.clip(df[feature], -1, 1)
        return df

    def observe(self) -> np.ndarray:
        if not self.env.road:
            return np.zeros(self.space().shape)
        df = pd.DataFrame.from_records([self.observer_vehicle.to_dict()])
        close_vehicles = self.env.road.close_objects_to(self.observer_vehicle,
                                                        self.env.PERCEPTION_DISTANCE,
                                                        count=self.vehicles_count - 1,
                                                        see_behind=self.see_behind,
                                                        sort=self.order == 'sorted',
                                                        vehicles_only=not self.include_obstacles)
        if close_vehicles:
            origin = self.observer_vehicle if not self.absolute else None
            vehicles_df = pd.DataFrame.from_records([
                v.to_dict(origin, observe_intentions=self.observe_intentions)
                for v in close_vehicles[-self.vehicles_count + 1:]
            ])
            df = pd.concat([df, vehicles_df], ignore_index=True)
        df = df[self.features]
        if self.normalize:
            df = self.normalize_obs(df)
        if df.shape[0] < self.vehicles_count:
            rows = np.zeros((self.vehicles_count - df.shape[0], len(self.features)))
            df = pd.concat([df, pd.DataFrame(data=rows, columns=self.features)], ignore_index=True)
        df = df[self.features]
        obs = df.values.copy()
        if self.order == 'shuffled':
            self.env.np_random.shuffle(obs[1:])
        return obs.astype(self.space().dtype)


class OccupancyGridObservation(ObservationType):
    FEATURES: List[str] = ['presence', 'vx', 'vy', 'on_road']
    GRID_SIZE: List[List[float]] = [[-5.5 * 5, 5.5 * 5], [-5.5 * 5, 5.5 * 5]]
    GRID_STEP: List[int] = [5, 5]

    def __init__(self,
                 env: 'AbstractEnv',
                 features: Optional[List[str]] = None,
                 grid_size: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
                 grid_step: Optional[Tuple[float, float]] = None,
                 features_range: Dict[str, List[float]] = None,
                 absolute: bool = False,
                 align_to_vehicle_axes: bool = False,
                 clip: bool = True,
                 as_image: bool = False,
                 **kwargs: dict) -> None:
        super().__init__(env)
        self.features = features if features is not None else self.FEATURES
        self.grid_size = np.array(grid_size) if grid_size is not None else np.array(self.GRID_SIZE)
        self.grid_step = np.array(grid_step) if grid_step is not None else np.array(self.GRID_STEP)
        grid_shape = np.asarray(np.floor(
            (self.grid_size[:, 1] - self.grid_size[:, 0]) / self.grid_step),
                                dtype=np.uint8)
        self.grid = np.zeros((len(self.features), *grid_shape))
        self.features_range = features_range
        self.absolute = absolute
        self.align_to_vehicle_axes = align_to_vehicle_axes
        self.clip = clip
        self.as_image = as_image

    def space(self) -> spaces.Space:
        if self.as_image:
            return spaces.Box(shape=self.grid.shape, low=0, high=255, dtype=np.uint8)
        else:
            return spaces.Box(shape=self.grid.shape, low=-np.inf, high=np.inf, dtype=np.float32)

    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.features_range:
            self.features_range = {
                'vx': [-2 * Vehicle.MAX_SPEED, 2 * Vehicle.MAX_SPEED],
                'vy': [-2 * Vehicle.MAX_SPEED, 2 * Vehicle.MAX_SPEED]
            }
        for feature, f_range in self.features_range.items():
            if feature in df:
                df[feature] = utils.lmap(df[feature], [f_range[0], f_range[1]], [-1, 1])
        return df

    def observe(self) -> np.ndarray:
        if not self.env.road:
            return np.zeros(self.space().shape)
        if self.absolute:
            raise NotImplementedError()
        else:
            self.grid.fill(np.nan)
            df = pd.DataFrame.from_records(
                [v.to_dict(self.observer_vehicle) for v in self.env.road.vehicles])
            df = self.normalize(df)
            for layer, feature in enumerate(self.features):
                if feature in df.columns:
                    for _, vehicle in df[::-1].iterrows():
                        x, y = (vehicle['x'], vehicle['y'])
                        if 'x' in self.features_range:
                            x = utils.lmap(
                                x, [-1, 1],
                                [self.features_range['x'][0], self.features_range['x'][1]])
                        if 'y' in self.features_range:
                            y = utils.lmap(
                                y, [-1, 1],
                                [self.features_range['y'][0], self.features_range['y'][1]])
                        cell = self.pos_to_index((x, y), relative=not self.absolute)
                        if 0 <= cell[1] < self.grid.shape[-2] and 0 <= cell[0] < self.grid.shape[-1]:
                            self.grid[layer, cell[1], cell[0]] = vehicle[feature]
                elif feature == 'on_road':
                    self.fill_road_layer_by_lanes(layer)
            obs = self.grid
            if self.clip:
                obs = np.clip(obs, -1, 1)
            if self.as_image:
                obs = ((np.clip(obs, -1, 1) + 1) / 2 * 255).astype(np.uint8)
            obs = np.nan_to_num(obs).astype(self.space().dtype)
            return obs

    def pos_to_index(self, position: Vector, relative: bool = False) -> Tuple[int, int]:
        if not relative:
            position -= self.observer_vehicle.position
        if self.align_to_vehicle_axes:
            c, s = (np.cos(self.observer_vehicle.heading), np.sin(self.observer_vehicle.heading))
            position = np.array([[c, s], [-s, c]]) @ position
        return (int(np.floor((position[0] - self.grid_size[0, 0]) / self.grid_step[0])),
                int(np.floor((position[1] - self.grid_size[1, 0]) / self.grid_step[1])))

    def index_to_pos(self, index: Tuple[int, int]) -> np.ndarray:
        position = np.array([(index[1] + 0.5) * self.grid_step[0] + self.grid_size[0, 0],
                             (index[0] + 0.5) * self.grid_step[1] + self.grid_size[1, 0]])
        if self.align_to_vehicle_axes:
            c, s = (np.cos(-self.observer_vehicle.heading), np.sin(-self.observer_vehicle.heading))
            position = np.array([[c, s], [-s, c]]) @ position
        position += self.observer_vehicle.position
        return position

    def fill_road_layer_by_lanes(self,
                                 layer_index: int,
                                 lane_perception_distance: float = 100) -> None:
        lane_waypoints_spacing = np.amin(self.grid_step)
        road = self.env.road
        for _from in road.network.graph.keys():
            for _to in road.network.graph[_from].keys():
                for lane in road.network.graph[_from][_to]:
                    origin, _ = lane.local_coordinates(self.observer_vehicle.position)
                    waypoints = np.arange(origin - lane_perception_distance,
                                          origin + lane_perception_distance,
                                          lane_waypoints_spacing).clip(0, lane.length)
                    for waypoint in waypoints:
                        cell = self.pos_to_index(lane.position(waypoint, 0))
                        if 0 <= cell[1] < self.grid.shape[-2] and 0 <= cell[0] < self.grid.shape[-1]:
                            self.grid[layer_index, cell[1], cell[0]] = 1

    def fill_road_layer_by_cell(self, layer_index) -> None:
        road = self.env.road
        for i, j in product(range(self.grid.shape[-2]), range(self.grid.shape[-1])):
            for _from in road.network.graph.keys():
                for _to in road.network.graph[_from].keys():
                    for lane in road.network.graph[_from][_to]:
                        if lane.on_lane(self.index_to_pos((i, j))):
                            self.grid[layer_index, i, j] = 1


class KinematicsGoalObservation(KinematicObservation):

    def __init__(self, env: 'AbstractEnv', scales: List[float], **kwargs: dict) -> None:
        self.scales = np.array(scales)
        super().__init__(env, **kwargs)

    def space(self) -> spaces.Space:
        try:
            obs = self.observe()
            return spaces.Dict(
                dict(desired_goal=spaces.Box(-np.inf,
                                             np.inf,
                                             shape=obs['desired_goal'].shape,
                                             dtype=np.float64),
                     achieved_goal=spaces.Box(-np.inf,
                                              np.inf,
                                              shape=obs['achieved_goal'].shape,
                                              dtype=np.float64),
                     observation=spaces.Box(-np.inf,
                                            np.inf,
                                            shape=obs['observation'].shape,
                                            dtype=np.float64)))
        except AttributeError:
            return spaces.Space()

    def observe(self) -> Dict[str, np.ndarray]:
        if not self.observer_vehicle:
            return OrderedDict([('observation', np.zeros((len(self.features), ))),
                                ('achieved_goal', np.zeros((len(self.features), ))),
                                ('desired_goal', np.zeros((len(self.features), )))])
        obs = np.ravel(pd.DataFrame.from_records([self.observer_vehicle.to_dict()])[self.features])
        goal = np.ravel(pd.DataFrame.from_records([self.env.goal.to_dict()])[self.features])
        obs = OrderedDict([('observation', obs / self.scales), ('achieved_goal', obs / self.scales),
                           ('desired_goal', goal / self.scales)])
        return obs


class AttributesObservation(ObservationType):

    def __init__(self, env: 'AbstractEnv', attributes: List[str], **kwargs: dict) -> None:
        self.env = env
        self.attributes = attributes

    def space(self) -> spaces.Space:
        try:
            obs = self.observe()
            return spaces.Dict({
                attribute:
                spaces.Box(-np.inf, np.inf, shape=obs[attribute].shape, dtype=np.float64)
                for attribute in self.attributes
            })
        except AttributeError:
            return spaces.Space()

    def observe(self) -> Dict[str, np.ndarray]:
        return OrderedDict([(attribute, getattr(self.env, attribute))
                            for attribute in self.attributes])


class MultiAgentObservation(ObservationType):

    def __init__(self, env: 'AbstractEnv', observation_config: dict, **kwargs) -> None:
        super().__init__(env)
        self.observation_config = observation_config
        self.agents_observation_types = []
        for vehicle in self.env.controlled_vehicles:
            obs_type = observation_factory(self.env, self.observation_config)
            obs_type.observer_vehicle = vehicle
            self.agents_observation_types.append(obs_type)

    def space(self) -> spaces.Space:
        return spaces.Tuple([obs_type.space() for obs_type in self.agents_observation_types])

    def observe(self) -> tuple:
        return tuple((obs_type.observe() for obs_type in self.agents_observation_types))


class TupleObservation(ObservationType):

    def __init__(self, env: 'AbstractEnv', observation_configs: List[dict], **kwargs) -> None:
        super().__init__(env)
        self.observation_types = [
            observation_factory(self.env, obs_config) for obs_config in observation_configs
        ]

    def space(self) -> spaces.Space:
        return spaces.Tuple([obs_type.space() for obs_type in self.observation_types])

    def observe(self) -> tuple:
        return tuple((obs_type.observe() for obs_type in self.observation_types))


class ExitObservation(KinematicObservation):

    def observe(self) -> np.ndarray:
        if not self.env.road:
            return np.zeros(self.space().shape)
        ego_dict = self.observer_vehicle.to_dict()
        exit_lane = self.env.road.network.get_lane(('1', '2', -1))
        ego_dict['x'] = exit_lane.local_coordinates(self.observer_vehicle.position)[0]
        df = pd.DataFrame.from_records([ego_dict])[self.features]
        close_vehicles = self.env.road.close_vehicles_to(self.observer_vehicle,
                                                         self.env.PERCEPTION_DISTANCE,
                                                         count=self.vehicles_count - 1,
                                                         see_behind=self.see_behind)
        if close_vehicles:
            origin = self.observer_vehicle if not self.absolute else None
            df = pd.concat([
                df,
                pd.DataFrame.from_records([
                    v.to_dict(origin, observe_intentions=self.observe_intentions)
                    for v in close_vehicles[-self.vehicles_count + 1:]
                ])[self.features]
            ],
                           ignore_index=True)
        if self.normalize:
            df = self.normalize_obs(df)
        if df.shape[0] < self.vehicles_count:
            rows = np.zeros((self.vehicles_count - df.shape[0], len(self.features)))
            df = pd.concat([df, pd.DataFrame(data=rows, columns=self.features)], ignore_index=True)
        df = df[self.features]
        obs = df.values.copy()
        if self.order == 'shuffled':
            self.env.np_random.shuffle(obs[1:])
        return obs


class LidarObservation(ObservationType):
    DISTANCE = 0
    SPEED = 1

    def __init__(self,
                 env,
                 cells: int = 16,
                 maximum_range: float = 60,
                 normalize: bool = True,
                 **kwargs):
        super().__init__(env, **kwargs)
        self.cells = cells
        self.maximum_range = maximum_range
        self.normalize = normalize
        self.angle = 2 * np.pi / self.cells
        self.grid = np.ones((self.cells, 1)) * float('inf')
        self.origin = None

    def space(self) -> spaces.Space:
        high = 1 if self.normalize else self.maximum_range
        return spaces.Box(shape=(self.cells, 2), low=-high, high=high, dtype=np.float32)

    def observe(self) -> np.ndarray:
        obs = self.trace(self.observer_vehicle.position, self.observer_vehicle.velocity).copy()
        if self.normalize:
            obs /= self.maximum_range
        return obs

    def trace(self, origin: np.ndarray, origin_velocity: np.ndarray) -> np.ndarray:
        self.origin = origin.copy()
        self.grid = np.ones((self.cells, 2)) * self.maximum_range
        for obstacle in self.env.road.vehicles + self.env.road.objects:
            if obstacle is self.observer_vehicle or not obstacle.solid:
                continue
            center_distance = np.linalg.norm(obstacle.position - origin)
            if center_distance > self.maximum_range:
                continue
            center_angle = self.position_to_angle(obstacle.position, origin)
            center_index = self.angle_to_index(center_angle)
            distance = center_distance - obstacle.WIDTH / 2
            if distance <= self.grid[center_index, self.DISTANCE]:
                direction = self.index_to_direction(center_index)
                velocity = (obstacle.velocity - origin_velocity).dot(direction)
                self.grid[center_index, :] = [distance, velocity]
            corners = utils.rect_corners(obstacle.position, obstacle.LENGTH, obstacle.WIDTH,
                                         obstacle.heading)
            angles = [self.position_to_angle(corner, origin) for corner in corners]
            min_angle, max_angle = (min(angles), max(angles))
            if min_angle < -np.pi / 2 < np.pi / 2 < max_angle:
                min_angle, max_angle = (max_angle, min_angle + 2 * np.pi)
            start, end = (self.angle_to_index(min_angle), self.angle_to_index(max_angle))
            if start < end:
                indexes = np.arange(start, end + 1)
            else:
                indexes = np.hstack([np.arange(start, self.cells), np.arange(0, end + 1)])
            for index in indexes:
                direction = self.index_to_direction(index)
                ray = [origin, origin + self.maximum_range * direction]
                distance = utils.distance_to_rect(ray, corners)
                if distance <= self.grid[index, self.DISTANCE]:
                    velocity = (obstacle.velocity - origin_velocity).dot(direction)
                    self.grid[index, :] = [distance, velocity]
        return self.grid

    def position_to_angle(self, position: np.ndarray, origin: np.ndarray) -> float:
        return np.arctan2(position[1] - origin[1], position[0] - origin[0]) + self.angle / 2

    def position_to_index(self, position: np.ndarray, origin: np.ndarray) -> int:
        return self.angle_to_index(self.position_to_angle(position, origin))

    def angle_to_index(self, angle: float) -> int:
        return int(np.floor(angle / self.angle)) % self.cells

    def index_to_direction(self, index: int) -> np.ndarray:
        return np.array([np.cos(index * self.angle), np.sin(index * self.angle)])


def observation_factory(env, config):
    observation_types = {
        'TimeToCollision': TimeToCollisionObservation,
        'Kinematics': KinematicObservation,
        'OccupancyGrid': OccupancyGridObservation,
        'KinematicsGoal': KinematicsGoalObservation,
        'GrayscaleObservation': GrayscaleObservation,
        'AttributesObservation': AttributesObservation,
        'MultiAgentObservation': MultiAgentObservation,
        'TupleObservation': TupleObservation,
        'LidarObservation': LidarObservation,
        'ExitObservation': ExitObservation
    }
    if config['type'] not in observation_types:
        raise ValueError('Unknown observation type: ' + config['type'])
    return observation_types[config['type']](env, **config)
