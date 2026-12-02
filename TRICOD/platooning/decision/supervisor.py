from dataclasses import dataclass
from enum import Enum

import numpy as np

from TRICOD.platooning.config import ExperimentConfig
from TRICOD.platooning.decision.control import DecisionMode
from TRICOD.platooning.state import VehicleKind, World, bumper_gap


class CoordinationPhase(Enum):
    RECONFIGURING = "reconfiguring"
    RECOVERING = "recovering"
    MAINTAINING = "maintaining"


@dataclass(frozen=True)
class RiskEnvelope:
    aligned: bool
    settled: bool
    occupied: bool
    minimum_ttc: float
    minimum_headway: float
    speed_spread: float
    critical: bool
    blockers: tuple[int, ...]


@dataclass(frozen=True)
class Transition:
    time: float
    previous: DecisionMode
    current: DecisionMode
    phase: CoordinationPhase
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class CoordinationStatus:
    mode: DecisionMode
    phase: CoordinationPhase
    risk: RiskEnvelope
    reasons: tuple[str, ...]
    time_in_mode: float
    recovery_progress: float


class FormationRiskEvaluator:

    def __init__(self, config: ExperimentConfig):
        self.config = config

    def evaluate(self, world: World, distance: float) -> RiskEnvelope:
        platoon = world.platoon
        settings = self.config.supervisor
        lanes = {v.lane(world.lane_width) for v in platoon}
        aligned = len(lanes) == 1 and all(v.target_lane == v.lane(world.lane_width)
                                          for v in platoon)
        settled = aligned and all(
            abs(v.y - v.target_lane * world.lane_width) <= settings.lateral_tolerance
            and abs(v.heading) <= settings.heading_tolerance for v in platoon)
        lower = min(v.x - v.length / 2 for v in platoon) - distance
        upper = max(v.x + v.length / 2 for v in platoon) + distance
        blockers = tuple(v.identifier for v in world.vehicles
                         if v.kind is not VehicleKind.CAV and v.x + v.length / 2 >= lower and v.x -
                         v.length / 2 <= upper)
        minimum_ttc = float("inf")
        minimum_headway = float("inf")
        for vehicle in platoon:
            for other in world.vehicles:
                if other.identifier == vehicle.identifier or other.x < vehicle.x:
                    continue
                lateral_overlap = abs(other.y - vehicle.y) <= (other.width + vehicle.width) / 2
                target_overlap = other.lane(world.lane_width) == vehicle.target_lane
                if not (lateral_overlap or target_overlap):
                    continue
                gap = bumper_gap(other, vehicle)
                closing = vehicle.velocity[0] - other.velocity[0]
                if gap <= 0:
                    minimum_ttc = 0.0
                elif closing > 1e-6:
                    minimum_ttc = min(minimum_ttc, gap / closing)
                if other.kind is not VehicleKind.CAV and vehicle.speed > 1e-6:
                    minimum_headway = min(minimum_headway, max(0.0, gap) / vehicle.speed)
        spread = float(np.ptp([v.speed for v in platoon]))
        critical = minimum_ttc < settings.critical_ttc or minimum_headway < settings.critical_headway
        critical = critical or any(v.crashed or not world.on_road(v) for v in platoon)
        return RiskEnvelope(aligned, settled, bool(blockers), minimum_ttc, minimum_headway, spread,
                            critical, blockers)


class CooperativeSupervisor:

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.evaluator = FormationRiskEvaluator(config)
        self.mode = DecisionMode.FORMATION_RECONFIGURATION
        self.phase = CoordinationPhase.RECONFIGURING
        self.mode_since = 0.0
        self.clear_since = None
        self.last_time = None
        self.status = None
        self.transitions: list[Transition] = []

    def transition(self, world: World, target: DecisionMode, reasons: tuple[str, ...]) -> None:
        if target is not self.mode:
            self.transitions.append(Transition(world.time, self.mode, target, self.phase, reasons))
            self.mode = target
            self.mode_since = world.time

    def select(self, world: World) -> DecisionMode:
        if self.last_time is not None and world.time < self.last_time:
            raise ValueError("Reset the coordinator before starting a new episode")
        self.last_time = world.time
        settings = self.config.supervisor
        distance = self.config.safety.routine_safe_distance
        if self.mode is DecisionMode.FORMATION_RECONFIGURATION:
            distance += settings.clearance_hysteresis
        risk = self.evaluator.evaluate(world, distance)
        reasons = []
        if risk.critical:
            reasons.append("critical_interaction")
        if risk.occupied:
            reasons.append("occupied_safety_region")
        if not risk.settled:
            reasons.append("formation_geometry")
        if risk.speed_spread > settings.speed_spread_tolerance:
            reasons.append("velocity_dispersion")
        if reasons:
            self.clear_since = None
            self.phase = CoordinationPhase.RECONFIGURING
            self.transition(world, DecisionMode.FORMATION_RECONFIGURATION, tuple(reasons))
        elif self.mode is DecisionMode.FORMATION_RECONFIGURATION:
            if self.clear_since is None:
                self.clear_since = world.time
            recovered = world.time - self.clear_since >= settings.recovery_duration
            dwell = world.time - self.mode_since >= settings.minimum_reconfiguration_duration
            if recovered and dwell:
                self.phase = CoordinationPhase.MAINTAINING
                reasons.append("formation_recovered")
                self.transition(world, DecisionMode.FORMATION_MAINTENANCE, tuple(reasons))
            else:
                self.phase = CoordinationPhase.RECOVERING
                reasons.append("recovery_confirmation")
        else:
            self.phase = CoordinationPhase.MAINTAINING
            reasons.append("formation_stable")
        progress = 0.0 if self.clear_since is None else min(1.0, (world.time - self.clear_since) /
                                                            max(settings.recovery_duration, 1e-9))
        self.status = CoordinationStatus(self.mode, self.phase, risk, tuple(reasons),
                                         world.time - self.mode_since, progress)
        return self.mode

    def reject_maintenance(self, world: World) -> None:
        self.clear_since = None
        self.phase = CoordinationPhase.RECONFIGURING
        reasons = ("maintenance_prediction_conflict", )
        self.transition(world, DecisionMode.FORMATION_RECONFIGURATION, reasons)
        risk = self.evaluator.evaluate(world, self.config.safety.routine_safe_distance)
        self.status = CoordinationStatus(self.mode, self.phase, risk, reasons, 0.0, 0.0)
