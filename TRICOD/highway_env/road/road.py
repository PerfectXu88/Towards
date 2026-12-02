import numpy as np
import logging
from typing import List, Tuple, Dict, TYPE_CHECKING, Optional
from TRICOD.highway_env.road.lane import LineType, StraightLane, AbstractLane, lane_from_config
from TRICOD.highway_env.vehicle.objects import Landmark
if TYPE_CHECKING:
    from TRICOD.highway_env.vehicle import kinematics, objects

logger = logging.getLogger(__name__)
LaneIndex = Tuple[str, str, int]
Route = List[LaneIndex]


class RoadNetwork(object):
    graph: Dict[str, Dict[str, List[AbstractLane]]]

    def __init__(self):
        self.graph = {}

    def add_lane(self, _from: str, _to: str, lane: AbstractLane) -> None:
        if _from not in self.graph:
            self.graph[_from] = {}
        if _to not in self.graph[_from]:
            self.graph[_from][_to] = []
        self.graph[_from][_to].append(lane)

    def get_lane(self, index: LaneIndex) -> AbstractLane:
        _from, _to, _id = index
        if _id is None:
            pass
        if _id is None and len(self.graph[_from][_to]) == 1:
            _id = 0
        return self.graph[_from][_to][_id]

    def get_closest_lane_index(self,
                               position: np.ndarray,
                               heading: Optional[float] = None) -> LaneIndex:
        indexes, distances = ([], [])
        for _from, to_dict in self.graph.items():
            for _to, lanes in to_dict.items():
                for _id, l in enumerate(lanes):
                    distances.append(l.distance_with_heading(position, heading))
                    indexes.append((_from, _to, _id))
        return indexes[int(np.argmin(distances))]

    def next_lane(self,
                  current_index: LaneIndex,
                  route: Route = None,
                  position: np.ndarray = None,
                  np_random: np.random.RandomState = np.random) -> LaneIndex:
        _from, _to, _id = current_index
        next_to = next_id = None
        if route:
            if route[0][:2] == current_index[:2]:
                route.pop(0)
            if route and route[0][0] == _to:
                _, next_to, next_id = route[0]
            elif route:
                logger.warning('Route {} does not start after current road {}.'.format(
                    route[0], current_index))
        long, lat = self.get_lane(current_index).local_coordinates(position)
        projected_position = self.get_lane(current_index).position(long, lateral=0)
        if not next_to:
            try:
                lanes_dists = [(next_to, *self.next_lane_given_next_road(
                    _from, _to, _id, next_to, next_id, projected_position))
                               for next_to in self.graph[_to].keys()]
                next_to, next_id, _ = min(lanes_dists, key=lambda x: x[-1])
            except KeyError:
                return current_index
        else:
            next_id, _ = self.next_lane_given_next_road(_from, _to, _id, next_to, next_id,
                                                        projected_position)
        return (_to, next_to, next_id)

    def next_lane_given_next_road(self, _from: str, _to: str, _id: int, next_to: str, next_id: int,
                                  position: np.ndarray) -> Tuple[int, float]:
        if len(self.graph[_from][_to]) == len(self.graph[_to][next_to]):
            if next_id is None:
                next_id = _id
        else:
            lanes = range(len(self.graph[_to][next_to]))
            next_id = min(lanes, key=lambda l: self.get_lane((_to, next_to, l)).distance(position))
        return (next_id, self.get_lane((_to, next_to, next_id)).distance(position))

    def bfs_paths(self, start: str, goal: str) -> List[List[str]]:
        queue = [(start, [start])]
        while queue:
            node, path = queue.pop(0)
            if node not in self.graph:
                yield []
            for _next in sorted([key for key in self.graph[node].keys() if key not in path]):
                if _next == goal:
                    yield (path + [_next])
                elif _next in self.graph:
                    queue.append((_next, path + [_next]))

    def shortest_path(self, start: str, goal: str) -> List[str]:
        return next(self.bfs_paths(start, goal), [])

    def all_side_lanes(self, lane_index: LaneIndex) -> List[LaneIndex]:
        return [(lane_index[0], lane_index[1], i)
                for i in range(len(self.graph[lane_index[0]][lane_index[1]]))]

    def side_lanes(self, lane_index: LaneIndex) -> List[LaneIndex]:
        _from, _to, _id = lane_index
        lanes = []
        if _id > 0:
            lanes.append((_from, _to, _id - 1))
        if _id < len(self.graph[_from][_to]) - 1:
            lanes.append((_from, _to, _id + 1))
        return lanes

    @staticmethod
    def is_same_road(lane_index_1: LaneIndex,
                     lane_index_2: LaneIndex,
                     same_lane: bool = False) -> bool:
        return lane_index_1[:2] == lane_index_2[:2] and (not same_lane
                                                         or lane_index_1[2] == lane_index_2[2])

    @staticmethod
    def is_leading_to_road(lane_index_1: LaneIndex,
                           lane_index_2: LaneIndex,
                           same_lane: bool = False) -> bool:
        return lane_index_1[1] == lane_index_2[0] and (not same_lane
                                                       or lane_index_1[2] == lane_index_2[2])

    def is_connected_road(self,
                          lane_index_1: LaneIndex,
                          lane_index_2: LaneIndex,
                          route: Route = None,
                          same_lane: bool = False,
                          depth: int = 0) -> bool:
        if RoadNetwork.is_same_road(lane_index_2, lane_index_1,
                                    same_lane) or RoadNetwork.is_leading_to_road(
                                        lane_index_2, lane_index_1, same_lane):
            return True
        if depth > 0:
            if route and route[0][:2] == lane_index_1[:2]:
                return self.is_connected_road(lane_index_1, lane_index_2, route[1:], same_lane,
                                              depth)
            elif route and route[0][0] == lane_index_1[1]:
                return self.is_connected_road(route[0], lane_index_2, route[1:], same_lane,
                                              depth - 1)
            else:
                _from, _to, _id = lane_index_1
                return any([
                    self.is_connected_road((_to, l1_to, _id), lane_index_2, route, same_lane,
                                           depth - 1) for l1_to in self.graph.get(_to, {}).keys()
                ])
        return False

    def lanes_list(self) -> List[AbstractLane]:
        return [lane for to in self.graph.values() for ids in to.values() for lane in ids]

    def lanes_dict(self) -> Dict[str, AbstractLane]:
        return {
            (from_, to_, i): lane
            for from_, tos in self.graph.items()
            for to_, ids in tos.items()
            for i, lane in enumerate(ids)
        }

    @staticmethod
    def straight_road_network(lanes: int = 4,
                              start: float = 0,
                              length: float = 10000,
                              angle: float = 0,
                              speed_limit: float = 30,
                              nodes_str: Optional[Tuple[str, str]] = None,
                              net: Optional['RoadNetwork'] = None) -> 'RoadNetwork':
        net = net or RoadNetwork()
        nodes_str = nodes_str or ('0', '1')
        for lane in range(lanes):
            origin = np.array([start, lane * StraightLane.DEFAULT_WIDTH])
            end = np.array([start + length, lane * StraightLane.DEFAULT_WIDTH])
            rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
            origin = rotation @ origin
            end = rotation @ end
            line_types = [
                LineType.CONTINUOUS_LINE if lane == 0 else LineType.STRIPED,
                LineType.CONTINUOUS_LINE if lane == lanes - 1 else LineType.NONE
            ]
            net.add_lane(*nodes_str,
                         StraightLane(origin, end, line_types=line_types, speed_limit=speed_limit))
        return net

    def position_heading_along_route(self, route: Route, longitudinal: float, lateral: float,
                                     current_lane_index: LaneIndex) -> Tuple[np.ndarray, float]:

        def _get_route_head_with_id(route_):
            lane_index_ = route_[0]
            if lane_index_[2] is None:
                id_ = current_lane_index[2] if current_lane_index[2] < len(
                    self.graph[current_lane_index[0]][current_lane_index[1]]) else 0
                lane_index_ = (lane_index_[0], lane_index_[1], id_)
            return lane_index_

        lane_index = _get_route_head_with_id(route)
        while len(route) > 1 and longitudinal > self.get_lane(lane_index).length:
            longitudinal -= self.get_lane(lane_index).length
            route = route[1:]
            lane_index = _get_route_head_with_id(route)
        return (self.get_lane(lane_index).position(longitudinal, lateral),
                self.get_lane(lane_index).heading_at(longitudinal))

    def random_lane_index(self, np_random: np.random.RandomState) -> LaneIndex:
        _from = np_random.choice(list(self.graph.keys()))
        _to = np_random.choice(list(self.graph[_from].keys()))
        _id = np_random.integers(len(self.graph[_from][_to]))
        return (_from, _to, _id)

    @classmethod
    def from_config(cls, config: dict) -> None:
        net = cls()
        for _from, to_dict in config.items():
            net.graph[_from] = {}
            for _to, lanes_dict in to_dict.items():
                net.graph[_from][_to] = []
                for lane_dict in lanes_dict:
                    net.graph[_from][_to].append(lane_from_config(lane_dict))
        return net

    def to_config(self) -> dict:
        graph_dict = {}
        for _from, to_dict in self.graph.items():
            graph_dict[_from] = {}
            for _to, lanes in to_dict.items():
                graph_dict[_from][_to] = []
                for lane in lanes:
                    graph_dict[_from][_to].append(lane.to_config())
        return graph_dict


class Road(object):

    def __init__(self,
                 network: RoadNetwork = None,
                 vehicles: List['kinematics.Vehicle'] = None,
                 road_objects: List['objects.RoadObject'] = None,
                 np_random: np.random.RandomState = None,
                 record_history: bool = False) -> None:
        self.network = network
        self.vehicles = vehicles or []
        self.objects = road_objects or []
        self.np_random = np_random if np_random else np.random.RandomState()
        self.record_history = record_history

    def close_objects_to(self,
                         vehicle: 'kinematics.Vehicle',
                         distance: float,
                         count: Optional[int] = None,
                         see_behind: bool = True,
                         sort: bool = True,
                         vehicles_only: bool = False) -> object:
        vehicles = [
            v for v in self.vehicles
            if np.linalg.norm(v.position - vehicle.position) < distance and v is not vehicle and (
                see_behind or -2 * vehicle.LENGTH < vehicle.lane_distance_to(v))
        ]
        obstacles = [
            o for o in self.objects
            if np.linalg.norm(o.position - vehicle.position) < distance and -2 *
            vehicle.LENGTH < vehicle.lane_distance_to(o)
        ]
        objects_ = vehicles if vehicles_only else vehicles + obstacles
        if sort:
            objects_ = sorted(objects_, key=lambda o: abs(vehicle.lane_distance_to(o)))
        if count:
            objects_ = objects_[:count]
        return objects_

    def close_vehicles_to(self,
                          vehicle: 'kinematics.Vehicle',
                          distance: float,
                          count: Optional[int] = None,
                          see_behind: bool = True,
                          sort: bool = True) -> object:
        return self.close_objects_to(vehicle, distance, count, see_behind, sort, vehicles_only=True)

    def act(self) -> None:
        for vehicle in self.vehicles:
            vehicle.act()

    def step(self, dt: float) -> None:
        for vehicle in self.vehicles:
            vehicle.step(dt)
        for i, vehicle in enumerate(self.vehicles):
            for other in self.vehicles[i + 1:]:
                vehicle.handle_collisions(other, dt)
            for other in self.objects:
                vehicle.handle_collisions(other, dt)

    def neighbour_vehicles(
        self,
        vehicle: 'kinematics.Vehicle',
        lane_index: LaneIndex = None
    ) -> Tuple[Optional['kinematics.Vehicle'], Optional['kinematics.Vehicle']]:
        lane_index = lane_index or vehicle.lane_index
        if not lane_index:
            return (None, None)
        lane = self.network.get_lane(lane_index)
        s = self.network.get_lane(lane_index).local_coordinates(vehicle.position)[0]
        s_front = s_rear = None
        v_front = v_rear = None
        for v in self.vehicles + self.objects:
            if v is not vehicle and (not isinstance(v, Landmark)):
                s_v, lat_v = lane.local_coordinates(v.position)
                if not lane.on_lane(v.position, s_v, lat_v, margin=1):
                    continue
                if s <= s_v and (s_front is None or s_v <= s_front):
                    s_front = s_v
                    v_front = v
                if s_v < s and (s_rear is None or s_v > s_rear):
                    s_rear = s_v
                    v_rear = v
        return (v_front, v_rear)

    def __repr__(self):
        return self.vehicles.__repr__()
