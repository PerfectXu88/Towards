from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from TRICOD.platooning.actions import Maneuver, legal_actions
from TRICOD.platooning.config import ExperimentConfig
from TRICOD.platooning.dynamics import circle_clearance, rectangle_clearance
from TRICOD.platooning.state import Vehicle, VehicleKind, World, bumper_gap
from TRICOD.platooning.simulation import apply_maneuvers, step_world


@dataclass(frozen=True)
class Prediction:
    frames: tuple[World, ...]

    def trajectory(self, identifier: int) -> tuple[Vehicle, ...]:
        return tuple(deepcopy(frame.vehicle(identifier)) for frame in self.frames)


@dataclass(frozen=True)
class SafetyAssessment:
    collision_free: bool
    minimum_clearance: float
    minimum_headway: float


@dataclass(frozen=True)
class SafetyDecision:
    executed: tuple[Maneuver, ...]
    safety_mask: np.ndarray
    probabilities: np.ndarray
    priority_order: tuple[int, ...]
    assessments: tuple[SafetyAssessment, ...]
    verified: bool


class TwinWorld:

    def __init__(self, config: ExperimentConfig):
        self.config = config

    def predict(self, observed: World, actions: dict[int, Maneuver]) -> Prediction:
        world = observed.clone()
        world.road.record_history = False
        apply_maneuvers(world, actions, self.config)
        frames = [world.clone()]
        for _ in range(self.config.safety.prediction_steps):
            step_world(world, self.config)
            frames.append(world.clone())
        return Prediction(tuple(frames))

    def predict_control(self, observed: World, controller) -> Prediction:
        world = observed.clone()
        world.road.record_history = False
        frames = [world.clone()]
        for step in range(self.config.safety.prediction_steps):
            if step % self.config.simulation.substeps == 0:
                commands = controller(world)
            step_world(world, self.config, commands)
            frames.append(world.clone())
        return Prediction(tuple(frames))

    def assess(self, prediction: Prediction, identifier: int) -> SafetyAssessment:
        first = prediction.frames[0]
        initial = first.vehicle(identifier)
        lanes = {initial.lane(first.lane_width), initial.target_lane}
        changing = len(lanes) > 1
        clearance = float("inf")
        headway = float("inf")
        on_road = True
        for frame in prediction.frames:
            vehicle = frame.vehicle(identifier)
            on_road = on_road and frame.on_road(vehicle) and not vehicle.crashed
            for other in frame.vehicles:
                if other.identifier == identifier:
                    continue
                geometry = rectangle_clearance if self.config.safety.collision_geometry == "rectangle" else circle_clearance
                clearance = min(clearance, geometry(vehicle, other))
                if other.lane(frame.lane_width) in lanes:
                    if changing:
                        gap = abs(other.x - vehicle.x) - (other.length + vehicle.length) / 2
                        headway = min(headway, gap)
                    elif other.x >= vehicle.x:
                        headway = min(headway, bumper_gap(other, vehicle))
        safe = on_road and clearance > self.config.safety.clearance
        return SafetyAssessment(safe, clearance, headway)


class SafetyProjection:

    def __init__(self, config: ExperimentConfig, rng: np.random.Generator):
        self.config = config
        self.rng = rng
        self.twin = TwinWorld(config)

    def priorities(self, world: World) -> tuple[int, ...]:
        scores = {}
        for vehicle in world.platoon:
            distances = [
                bumper_gap(other, vehicle) for other in world.vehicles
                if other.kind is not VehicleKind.CAV and other.lane(world.lane_width) ==
                vehicle.lane(world.lane_width) and other.x >= vehicle.x
            ]
            headway = min(distances, default=self.config.observation.vision_distance)
            time_headway = max(headway, 1e-6) / max(vehicle.speed, 1e-6)
            noise = self.rng.uniform(-self.config.safety.priority_noise,
                                     self.config.safety.priority_noise)
            scores[vehicle.identifier] = -np.log(time_headway) + noise
        return tuple(sorted(scores, key=lambda identifier: scores[identifier], reverse=True))

    def project(self,
                world: World,
                probabilities: np.ndarray,
                deterministic: bool = False) -> SafetyDecision:
        platoon = world.platoon
        probabilities = np.asarray(probabilities, dtype=float)
        if probabilities.shape != (len(platoon), len(Maneuver)):
            raise ValueError("The shared policy must provide five probabilities per vehicle")
        if not np.isfinite(probabilities).all() or (probabilities
                                                    < 0).any() or (probabilities.sum(-1)
                                                                   <= 0).any():
            raise ValueError("Invalid policy probabilities")
        probabilities = probabilities / probabilities.sum(-1, keepdims=True)
        index_of = {v.identifier: i for i, v in enumerate(platoon)}
        order = self.priorities(world)
        executed = {}
        masks = np.zeros((len(platoon), len(Maneuver)), dtype=bool)
        refined = np.zeros_like(probabilities)
        for identifier in order:
            index = index_of[identifier]
            vehicle = world.vehicle(identifier)
            legal = legal_actions(vehicle, world, self.config.vehicle)
            assessments = {}
            for action in Maneuver:
                if not legal[action]:
                    continue
                prediction = self.twin.predict(world, {**executed, identifier: action})
                assessments[action] = self.twin.assess(prediction, identifier)
            safe = [
                action for action, assessment in assessments.items() if assessment.collision_free
            ]
            alternatives = safe or list(assessments)
            replacement = max(alternatives, key=lambda action: assessments[action].minimum_headway)
            masks[index, safe] = True
            refined[index] = probabilities[index] * masks[index]
            if refined[index].sum() > 0:
                refined[index] /= refined[index].sum()
            else:
                masks[index] = False
                masks[index, replacement] = True
                refined[index, replacement] = 1.0
            if deterministic:
                selected = Maneuver(int(np.argmax(refined[index])))
            else:
                selected = Maneuver(int(self.rng.choice(len(Maneuver), p=refined[index])))
            executed[identifier] = selected
        joint_prediction = self.twin.predict(world, executed)
        assessments = tuple(self.twin.assess(joint_prediction, v.identifier) for v in platoon)
        return SafetyDecision(
            tuple(executed[v.identifier] for v in platoon),
            masks,
            refined,
            order,
            assessments,
            all(assessment.collision_free for assessment in assessments),
        )

    def repair(self, world: World, proposed: tuple[Maneuver, ...]) -> SafetyDecision:
        probabilities = np.eye(len(Maneuver))[np.asarray(proposed, dtype=int)]
        return self.project(world, probabilities, deterministic=True)
