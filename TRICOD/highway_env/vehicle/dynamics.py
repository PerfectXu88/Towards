from typing import Tuple, Callable
import numpy as np
import matplotlib.pyplot as plt
from TRICOD.highway_env.road.road import Road
from TRICOD.highway_env.utils import Vector
from TRICOD.highway_env.vehicle.kinematics import Vehicle


def rk4(func: Callable, state: np.ndarray, dt: float = 0.01, t: float = 0, **kwargs):
    f1 = func(t, state, **kwargs)
    f2 = func(t + dt / 2, state + f1 * (dt / 2), **kwargs)
    f3 = func(t + dt / 2, state + f2 * (dt / 2), **kwargs)
    f4 = func(t + dt, state + f3 * dt, **kwargs)
    return state + dt / 6 * (f1 + 2 * f2 + 2 * f3 + f4)


class BicycleVehicle(Vehicle):
    MASS: float = 1
    LENGTH_A: float = Vehicle.LENGTH / 2
    LENGTH_B: float = Vehicle.LENGTH / 2
    INERTIA_Z: float = 1 / 12 * MASS * (Vehicle.LENGTH**2 + Vehicle.WIDTH**2)
    FRICTION_FRONT: float = 15.0 * MASS
    FRICTION_REAR: float = 15.0 * MASS
    MAX_ANGULAR_SPEED: float = 2 * np.pi
    MAX_SPEED: float = 15

    def __init__(self, road: Road, position: Vector, heading: float = 0, speed: float = 0) -> None:
        super().__init__(road, position, heading, speed)
        self.lateral_speed = 0
        self.yaw_rate = 0
        self.theta = None
        self.A_lat, self.B_lat = self.lateral_lpv_dynamics()

    @property
    def state(self) -> np.ndarray:
        return np.array([[self.position[0]], [self.position[1]], [self.heading], [self.speed],
                         [self.lateral_speed], [self.yaw_rate]])

    @property
    def derivative(self):
        return self.derivative_func(None, self.state)

    def derivative_func(self, time: float, state: np.ndarray, **kwargs) -> np.ndarray:
        del time
        heading, speed, lateral_speed, yaw_rate = state[2:, 0]
        delta_f = self.action['steering']
        delta_r = 0
        theta_vf = np.arctan2(lateral_speed + self.LENGTH_A * yaw_rate, speed)
        theta_vr = np.arctan2(lateral_speed - self.LENGTH_B * yaw_rate, speed)
        f_yf = 2 * self.FRICTION_FRONT * (delta_f - theta_vf)
        f_yr = 2 * self.FRICTION_REAR * (delta_r - theta_vr)
        if abs(speed) < 1:
            f_yf = -self.MASS * lateral_speed - self.INERTIA_Z / self.LENGTH_A * yaw_rate
            f_yr = -self.MASS * lateral_speed + self.INERTIA_Z / self.LENGTH_A * yaw_rate
        d_lateral_speed = 1 / self.MASS * (f_yf + f_yr) - yaw_rate * speed
        d_yaw_rate = 1 / self.INERTIA_Z * (self.LENGTH_A * f_yf - self.LENGTH_B * f_yr)
        c, s = (np.cos(heading), np.sin(heading))
        R = np.array(((c, -s), (s, c)))
        speed = R @ np.array([speed, lateral_speed])
        return np.array([[speed[0]], [speed[1]], [yaw_rate], [self.action['acceleration']],
                         [d_lateral_speed], [d_yaw_rate]])

    @property
    def derivative_linear(self) -> np.ndarray:
        x = np.array([[self.lateral_speed], [self.yaw_rate]])
        u = np.array([[self.action['steering']]])
        self.A_lat, self.B_lat = self.lateral_lpv_dynamics()
        dx = self.A_lat @ x + self.B_lat @ u
        c, s = (np.cos(self.heading), np.sin(self.heading))
        R = np.array(((c, -s), (s, c)))
        speed = R @ np.array([self.speed, self.lateral_speed])
        return np.array([[speed[0]], [speed[1]], [self.yaw_rate], [self.action['acceleration']],
                         dx[0], dx[1]])

    def step(self, dt: float) -> None:
        self.clip_actions()
        new_state = rk4(self.derivative_func, self.state, dt=dt)
        self.position = new_state[0:2, 0]
        self.heading = new_state[2, 0]
        self.speed = new_state[3, 0]
        self.lateral_speed = new_state[4, 0]
        self.yaw_rate = new_state[5, 0]
        self.on_state_update()

    def clip_actions(self) -> None:
        super().clip_actions()
        self.action['steering'] = np.clip(self.action['steering'], -np.pi / 2, np.pi / 2)
        self.yaw_rate = np.clip(self.yaw_rate, -self.MAX_ANGULAR_SPEED, self.MAX_ANGULAR_SPEED)

    def lateral_lpv_structure(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        B = np.array([[2 * self.FRICTION_FRONT / self.MASS],
                      [self.FRICTION_FRONT * self.LENGTH_A / self.INERTIA_Z]])
        speed_body_x = self.speed
        A0 = np.array([[0, -speed_body_x], [0, 0]])
        if abs(speed_body_x) < 1:
            return (A0, np.zeros((2, 2, 2)), B * 0)
        phi = np.array(
            [[[-2 / (self.MASS * speed_body_x), -2 * self.LENGTH_A / (self.MASS * speed_body_x)],
              [
                  -2 * self.LENGTH_A / (self.INERTIA_Z * speed_body_x),
                  -2 * self.LENGTH_A**2 / (self.INERTIA_Z * speed_body_x)
              ]],
             [[-2 / (self.MASS * speed_body_x), 2 * self.LENGTH_B / (self.MASS * speed_body_x)],
              [
                  2 * self.LENGTH_B / (self.INERTIA_Z * speed_body_x),
                  -2 * self.LENGTH_B**2 / (self.INERTIA_Z * speed_body_x)
              ]]])
        return (A0, phi, B)

    def lateral_lpv_dynamics(self) -> Tuple[np.ndarray, np.ndarray]:
        A0, phi, B = self.lateral_lpv_structure()
        self.theta = np.array([self.FRICTION_FRONT, self.FRICTION_REAR])
        A = A0 + np.tensordot(self.theta, phi, axes=[0, 0])
        return (A, B)

    def full_lateral_lpv_structure(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        A_lat, phi_lat, B_lat = self.lateral_lpv_structure()
        speed_body_x = self.speed
        A_top = np.array([[0, speed_body_x, 1, 0], [0, 0, 0, 1]])
        A0 = np.concatenate((A_top, np.concatenate((np.zeros((2, 2)), A_lat), axis=1)))
        phi = np.array([
            np.concatenate((np.zeros((2, 4)), np.concatenate((np.zeros((2, 2)), phi_i), axis=1)))
            for phi_i in phi_lat
        ])
        B = np.concatenate((np.zeros((2, 1)), B_lat))
        return (A0, phi, B)

    def full_lateral_lpv_dynamics(self) -> Tuple[np.ndarray, np.ndarray]:
        A0, phi, B = self.full_lateral_lpv_structure()
        self.theta = [self.FRICTION_FRONT, self.FRICTION_REAR]
        A = A0 + np.tensordot(self.theta, phi, axes=[0, 0])
        return (A, B)
