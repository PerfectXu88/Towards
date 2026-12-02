import numpy as np

from TRICOD.highway_env.vehicle.behavior import IDMVehicle
from TRICOD.highway_env.vehicle.controller import ControlledVehicle
from TRICOD.highway_env.vehicle.objects import Obstacle
from TRICOD.platooning.config import ExperimentConfig
from TRICOD.platooning.state import Driver, VehicleKind


class PlatoonVehicle(ControlledVehicle):
    kind = VehicleKind.CAV

    def configure(self, identifier: int, config: ExperimentConfig) -> None:
        self.identifier = identifier
        self.LENGTH = config.vehicle.length
        self.WIDTH = config.vehicle.width
        self.WHEELBASE = config.vehicle.wheelbase
        self.diagonal = float(np.hypot(self.LENGTH, self.WIDTH))
        self.MIN_SPEED = 0.0
        self.MAX_SPEED = config.vehicle.maximum_speed
        self.MAX_ACCELERATION = config.vehicle.maximum_acceleration
        self.MAX_DECELERATION = config.vehicle.maximum_deceleration
        self.MAX_STEERING_ANGLE = config.vehicle.maximum_steering
        self.DELTA_SPEED = config.control.speed_increment
        self.KP_A = config.control.speed_gain
        self.KP_HEADING = config.control.heading_gain
        self.KP_LATERAL = config.control.lateral_gain
        self.color = (230, 70, 70)
        self.driver = None

    def clip_actions(self) -> None:
        super().clip_actions()
        self.action["acceleration"] = float(
            np.clip(self.action["acceleration"], -self.MAX_DECELERATION, self.MAX_ACCELERATION))
        self.action["steering"] = float(
            np.clip(self.action["steering"], -self.MAX_STEERING_ANGLE, self.MAX_STEERING_ANGLE))

    def step(self, dt: float) -> None:
        self.action["acceleration"] = max(self.action["acceleration"], -self.speed / dt)
        super().step(dt)


class HumanVehicle(IDMVehicle):
    kind = VehicleKind.HDV

    def configure(self, identifier: int, driver: Driver, config: ExperimentConfig) -> None:
        self.identifier = identifier
        self.driver = driver
        self.LENGTH = config.vehicle.length
        self.WIDTH = config.vehicle.width
        self.WHEELBASE = config.vehicle.wheelbase
        self.diagonal = float(np.hypot(self.LENGTH, self.WIDTH))
        self.MIN_SPEED = 0.0
        self.MAX_SPEED = config.vehicle.maximum_speed
        self.ACC_MAX = config.vehicle.maximum_deceleration
        self.COMFORT_ACC_MAX = driver.acceleration
        self.COMFORT_ACC_MIN = -driver.comfortable_braking
        self.DISTANCE_WANTED = driver.minimum_gap + self.LENGTH
        self.TIME_WANTED = driver.time_headway
        self.POLITENESS = driver.politeness
        self.LANE_CHANGE_MIN_ACC_GAIN = driver.lane_change_gain
        self.LANE_CHANGE_MAX_BRAKING_IMPOSED = driver.safe_braking
        self.target_speed = driver.desired_speed
        self.MAX_STEERING_ANGLE = config.vehicle.maximum_steering
        self.color = (70, 180, 90)

    def step(self, dt: float) -> None:
        self.action["acceleration"] = max(self.action["acceleration"], -self.speed / dt)
        super().step(dt)


class AccidentObstacle(Obstacle):
    kind = VehicleKind.OBSTACLE

    def configure(self, identifier: int, config: ExperimentConfig) -> None:
        self.identifier = identifier
        self.LENGTH = config.vehicle.length
        self.WIDTH = config.vehicle.width
        self.diagonal = float(np.hypot(self.LENGTH, self.WIDTH))
        self.driver = None
