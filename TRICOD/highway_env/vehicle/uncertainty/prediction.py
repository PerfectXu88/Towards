import copy
from typing import List, Tuple, Callable, Union, TYPE_CHECKING
import numpy as np
from TRICOD.highway_env import utils
from TRICOD.highway_env.interval import polytope, vector_interval_section, integrator_interval, interval_negative_part, intervals_diff, intervals_product, LPV, interval_absolute_to_local, interval_local_to_absolute
from TRICOD.highway_env.road.road import Route, LaneIndex, Road
from TRICOD.highway_env.utils import Vector
from TRICOD.highway_env.vehicle.behavior import LinearVehicle
from TRICOD.highway_env.vehicle.controller import MDPVehicle
from TRICOD.highway_env.vehicle.kinematics import Vehicle
if TYPE_CHECKING:
    from TRICOD.highway_env.vehicle.objects import RoadObject

Polytope = Tuple[np.ndarray, List[np.ndarray]]


class IntervalVehicle(LinearVehicle):

    def __init__(self,
                 road: Road,
                 position: Vector,
                 heading: float = 0,
                 speed: float = 0,
                 target_lane_index: LaneIndex = None,
                 target_speed: float = None,
                 route: Route = None,
                 enable_lane_change: bool = True,
                 timer: float = None,
                 theta_a_i: List[List[float]] = None,
                 theta_b_i: List[List[float]] = None,
                 data: dict = None) -> None:
        super().__init__(road, position, heading, speed, target_lane_index, target_speed, route,
                         enable_lane_change, timer)
        self.theta_a_i = theta_a_i if theta_a_i is not None else LinearVehicle.ACCELERATION_RANGE
        self.theta_b_i = theta_b_i if theta_b_i is not None else LinearVehicle.STEERING_RANGE
        self.data = data
        self.interval = VehicleInterval(self)
        self.trajectory = []
        self.interval_trajectory = []
        self.longitudinal_lpv, self.lateral_lpv = (None, None)
        self.previous_target_lane_index = self.target_lane_index

    @classmethod
    def create_from(cls, vehicle: LinearVehicle) -> 'IntervalVehicle':
        v = cls(vehicle.road,
                vehicle.position,
                heading=vehicle.heading,
                speed=vehicle.speed,
                target_lane_index=getattr(vehicle, 'target_lane_index', None),
                target_speed=getattr(vehicle, 'target_speed', None),
                route=getattr(vehicle, 'route', None),
                timer=getattr(vehicle, 'timer', None),
                theta_a_i=getattr(vehicle, 'theta_a_i', None),
                theta_b_i=getattr(vehicle, 'theta_b_i', None),
                data=getattr(vehicle, 'data', None))
        return v

    def step(self, dt: float, mode: str = 'partial') -> None:
        self.store_trajectories()
        if self.crashed:
            self.interval = VehicleInterval(self)
        elif mode == 'partial':
            self.partial_observer_step(dt)
        elif mode == 'predictor':
            self.predictor_step(dt)
        super().step(dt)

    def observer_step(self, dt: float) -> None:
        position_i = self.interval.position
        v_i = self.interval.speed
        psi_i = self.interval.heading
        front_interval = self.get_front_interval()
        phi_a_i = np.zeros((2, 3))
        phi_a_i[:, 0] = [0, 0]
        if front_interval:
            phi_a_i[:, 1] = interval_negative_part(intervals_diff(front_interval.speed, v_i))
            lane_psi = self.lane.heading_at(self.lane.local_coordinates(self.position)[0])
            lane_direction = [np.cos(lane_psi), np.sin(lane_psi)]
            diff_i = intervals_diff(front_interval.position, position_i)
            d_i = vector_interval_section(diff_i, lane_direction)
            d_safe_i = self.DISTANCE_WANTED + self.TIME_WANTED * v_i
            phi_a_i[:, 2] = interval_negative_part(intervals_diff(d_i, d_safe_i))
        phi_b_i = None
        lanes = self.get_followed_lanes()
        for lane_index in lanes:
            lane = self.road.network.get_lane(lane_index)
            longitudinal_pursuit = lane.local_coordinates(
                self.position)[0] + self.speed * self.TAU_PURSUIT
            lane_psi = lane.heading_at(longitudinal_pursuit)
            _, lateral_i = interval_absolute_to_local(position_i, lane)
            lateral_i = -np.flip(lateral_i)
            i_v_i = 1 / np.flip(v_i, 0)
            phi_b_i_lane = np.transpose(np.array([[0, 0], intervals_product(lateral_i, i_v_i)]))
            if phi_b_i is None:
                phi_b_i = phi_b_i_lane
            else:
                phi_b_i[0] = np.minimum(phi_b_i[0], phi_b_i_lane[0])
                phi_b_i[1] = np.maximum(phi_b_i[1], phi_b_i_lane[1])
        a_i = intervals_product(self.theta_a_i, phi_a_i)
        b_i = intervals_product(self.theta_b_i, phi_b_i)
        keep_stability = False
        if keep_stability:
            dv_i = integrator_interval(v_i - self.target_speed, self.theta_a_i[:, 0])
        else:
            dv_i = intervals_product(self.theta_a_i[:, 0], self.target_speed - np.flip(v_i, 0))
        dv_i += a_i
        dv_i = np.clip(dv_i, -self.ACC_MAX, self.ACC_MAX)
        keep_stability = True
        if keep_stability:
            delta_psi = list(map(utils.wrap_to_pi, psi_i - lane_psi))
            d_psi_i = integrator_interval(delta_psi, self.theta_b_i[:, 0])
        else:
            d_psi_i = intervals_product(self.theta_b_i[:, 0], lane_psi - np.flip(psi_i, 0))
        d_psi_i += b_i
        cos_i = [
            -1 if psi_i[0] <= np.pi <= psi_i[1] else min(map(np.cos, psi_i)),
            1 if psi_i[0] <= 0 <= psi_i[1] else max(map(np.cos, psi_i))
        ]
        sin_i = [
            -1 if psi_i[0] <= -np.pi / 2 <= psi_i[1] else min(map(np.sin, psi_i)),
            1 if psi_i[0] <= np.pi / 2 <= psi_i[1] else max(map(np.sin, psi_i))
        ]
        dx_i = intervals_product(v_i, cos_i)
        dy_i = intervals_product(v_i, sin_i)
        self.interval.speed += dv_i * dt
        self.interval.heading += d_psi_i * dt
        self.interval.position[:, 0] += dx_i * dt
        self.interval.position[:, 1] += dy_i * dt
        noise = 0.3
        self.interval.position[:, 0] += noise * dt * np.array([-1, 1])
        self.interval.position[:, 1] += noise * dt * np.array([-1, 1])
        self.interval.heading += noise * dt * np.array([-1, 1])

    def predictor_step(self, dt: float) -> None:
        self.predictor_init()
        if self.target_lane_index != self.previous_target_lane_index:
            position_i = self.interval.position
            target_lane = self.road.network.get_lane(self.target_lane_index)
            previous_target_lane = self.road.network.get_lane(self.previous_target_lane_index)
            longi_i, lat_i = interval_absolute_to_local(position_i, target_lane)
            psi_i = self.interval.heading + target_lane.heading_at(
                longi_i.mean()) - previous_target_lane.heading_at(longi_i.mean())
            x_i_local_unrotated = np.transpose([lat_i, psi_i])
            new_x_i_t = self.lateral_lpv.change_coordinates(x_i_local_unrotated,
                                                            back=False,
                                                            interval=True)
            delta = new_x_i_t.mean(axis=0) - self.lateral_lpv.x_i_t.mean(axis=0)
            self.lateral_lpv.x_i_t += delta
            x_i_local_unrotated = self.longitudinal_lpv.change_coordinates(
                self.longitudinal_lpv.x_i_t, back=True, interval=True)
            x_i_local_unrotated[:, 0] = longi_i
            new_x_i_t = self.longitudinal_lpv.change_coordinates(x_i_local_unrotated,
                                                                 back=False,
                                                                 interval=True)
            self.longitudinal_lpv.x_i_t += new_x_i_t.mean(
                axis=0) - self.longitudinal_lpv.x_i_t.mean(axis=0)
            self.previous_target_lane_index = self.target_lane_index
        self.longitudinal_lpv.step(dt)
        self.lateral_lpv.step(dt)
        x_i_long = self.longitudinal_lpv.change_coordinates(self.longitudinal_lpv.x_i_t,
                                                            back=True,
                                                            interval=True)
        x_i_lat = self.lateral_lpv.change_coordinates(self.lateral_lpv.x_i_t,
                                                      back=True,
                                                      interval=True)
        target_lane = self.road.network.get_lane(self.target_lane_index)
        position_i = interval_local_to_absolute(x_i_long[:, 0], x_i_lat[:, 0], target_lane)
        self.interval.position = position_i
        self.interval.speed = x_i_long[:, 2]
        self.interval.heading = x_i_lat[:, 1]

    def predictor_init(self) -> None:
        position_i = self.interval.position
        target_lane = self.road.network.get_lane(self.target_lane_index)
        longi_i, lat_i = interval_absolute_to_local(position_i, target_lane)
        v_i = self.interval.speed
        psi_i = self.interval.heading - self.lane.heading_at(longi_i.mean())
        if not self.longitudinal_lpv:
            front_interval = self.get_front_interval()
            if front_interval:
                f_longi_i, _ = interval_absolute_to_local(front_interval.position, target_lane)
                f_pos = f_longi_i[0]
                f_vel = front_interval.speed[0]
            else:
                f_pos, f_vel = (0, 0)
            x0 = [longi_i[0], f_pos, v_i[0], f_vel]
            center = [
                -self.DISTANCE_WANTED - self.target_speed * self.TIME_WANTED, 0, self.target_speed,
                self.target_speed
            ]
            noise = 1
            b = np.eye(4)
            d = np.array([[1], [0], [0], [0]])
            omega_i = np.array([[-1], [1]]) * noise
            u = [[self.target_speed], [self.target_speed], [0], [0]]
            a0, da = self.longitudinal_matrix_polytope()
            self.longitudinal_lpv = LPV(x0, a0, da, b, d, omega_i, u, center=center)
            if not self.lateral_lpv:
                x0 = [lat_i[0], psi_i[0]]
                center = [0, 0]
                noise = 0.5
                b = np.identity(2)
                d = np.array([[1], [0]])
                omega_i = np.array([[-1], [1]]) * noise
                u = [[0], [0]]
                a0, da = self.lateral_matrix_polytope()
                self.lateral_lpv = LPV(x0, a0, da, b, d, omega_i, u, center=center)

    def longitudinal_matrix_polytope(self) -> Polytope:
        return IntervalVehicle.parameter_box_to_polytope(self.theta_a_i,
                                                         self.longitudinal_structure)

    def lateral_matrix_polytope(self) -> Polytope:
        return IntervalVehicle.parameter_box_to_polytope(self.theta_b_i, self.lateral_structure)

    @staticmethod
    def parameter_box_to_polytope(parameter_box: np.ndarray, structure: Callable) -> Polytope:
        a, phi = structure()
        a_theta = lambda params: a + np.tensordot(phi, params, axes=[0, 0])
        return polytope(a_theta, parameter_box)

    def get_front_interval(self) -> 'VehicleInterval':
        front_vehicle, _ = self.road.neighbour_vehicles(self)
        if front_vehicle:
            if isinstance(front_vehicle, IntervalVehicle):
                front_interval = front_vehicle.interval
            else:
                front_interval = IntervalVehicle.create_from(front_vehicle).interval
        else:
            front_interval = None
        return front_interval

    def get_followed_lanes(self,
                           lane_change_model: str = 'model',
                           squeeze: bool = True) -> List[LaneIndex]:
        lanes = []
        if lane_change_model == 'model':
            lanes = [self.target_lane_index]
        elif lane_change_model == 'all':
            lanes = self.road.network.side_lanes(self.target_lane_index) + [self.target_lane_index]
        elif lane_change_model == 'right':
            lanes = [self.target_lane_index]
            _from, _to, _id = self.target_lane_index
            if _id < len(self.road.network.graph[_from][_to]) - 1 and self.road.network.get_lane(
                (_from, _to, _id + 1)).is_reachable_from(self.position):
                lanes += [(_from, _to, _id + 1)]
            elif not squeeze:
                lanes += [self.target_lane_index]
        return lanes

    def partial_observer_step(self, dt: float, alpha: float = 0) -> None:
        o = self.interval
        v_minus = IntervalVehicle.create_from(self)
        v_minus.interval = copy.deepcopy(self.interval)
        v_minus.interval.position[1, :] = (1 - alpha) * o.position[0, :] + alpha * o.position[1, :]
        v_minus.interval.speed[1] = (1 - alpha) * o.speed[0] + alpha * o.speed[1]
        v_minus.interval.heading[1] = (1 - alpha) * o.heading[0] + alpha * o.heading[1]
        v_plus = IntervalVehicle.create_from(self)
        v_plus.interval = copy.deepcopy(self.interval)
        v_plus.interval.position[0, :] = alpha * o.position[0, :] + (1 - alpha) * o.position[1, :]
        v_plus.interval.speed[0] = alpha * o.speed[0] + (1 - alpha) * o.speed[1]
        v_plus.interval.heading[0] = alpha * o.heading[0] + (1 - alpha) * o.heading[1]
        v_minus.road = copy.copy(v_minus.road)
        v_minus.road.vehicles = [v if v is not self else v_minus for v in v_minus.road.vehicles]
        v_plus.road = copy.copy(v_plus.road)
        v_plus.road.vehicles = [v if v is not self else v_plus for v in v_plus.road.vehicles]
        v_minus.observer_step(dt)
        v_plus.observer_step(dt)
        self.interval.position = np.array(
            [v_minus.interval.position[0], v_plus.interval.position[1]])
        self.interval.speed = np.array([v_minus.interval.speed[0], v_plus.interval.speed[1]])
        self.interval.heading = np.array([
            min(v_minus.interval.heading[0], v_plus.interval.heading[0]),
            max(v_minus.interval.heading[1], v_plus.interval.heading[1])
        ])

    def store_trajectories(self) -> None:
        self.trajectory.append(LinearVehicle.create_from(self))
        self.interval_trajectory.append(copy.deepcopy(self.interval))

    def handle_collisions(self, other: 'RoadObject', dt: float) -> None:
        if not isinstance(other, MDPVehicle):
            super().handle_collisions(other)
            return
        if not self.collidable or self.crashed or other is self:
            return
        if not utils.point_in_rectangle(other.position, self.interval.position[0] - self.LENGTH,
                                        self.interval.position[1] + self.LENGTH):
            return
        projection = np.minimum(np.maximum(other.position, self.interval.position[0]),
                                self.interval.position[1])
        if utils.rotated_rectangles_intersect(
            (projection, self.LENGTH, self.WIDTH, self.heading),
            (other.position, 0.9 * other.LENGTH, 0.9 * other.WIDTH, other.heading)):
            self.speed = other.speed = min(self.speed, other.speed)
            self.crashed = other.crashed = True


class VehicleInterval(object):

    def __init__(self, vehicle: Vehicle) -> None:
        self.position = np.array([vehicle.position, vehicle.position], dtype=float)
        self.speed = np.array([vehicle.speed, vehicle.speed], dtype=float)
        self.heading = np.array([vehicle.heading, vehicle.heading], dtype=float)
