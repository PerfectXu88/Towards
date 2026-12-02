import numpy as np

from TRICOD.highway_env.road.lane import LineType, StraightLane
from TRICOD.highway_env.road.road import Road, RoadNetwork
from TRICOD.highway_env.vehicle.kinematics import Vehicle as KinematicVehicle
from TRICOD.platooning.actions import Maneuver, legal_actions, set_target
from TRICOD.platooning.config import ExperimentConfig
from TRICOD.platooning.dynamics import Actuation
from TRICOD.platooning.state import Vehicle, VehicleKind, World
from TRICOD.platooning.vehicles import AccidentObstacle, HumanVehicle, PlatoonVehicle


def create_road(config: ExperimentConfig, rng: np.random.Generator) -> Road:
    scenario = config.scenario
    lower = min(
        0.0, scenario.platoon_origin[0] + scenario.traffic_window[0] -
        config.observation.vision_distance)
    upper = scenario.platoon_origin[1] + scenario.traffic_window[
        1] + config.observation.vision_distance
    upper += max(scenario.completion_distance,
                 scenario.episode_duration * config.vehicle.maximum_speed)
    network = RoadNetwork()
    for lane in range(scenario.lanes):
        line_types = (
            LineType.CONTINUOUS_LINE if lane == 0 else LineType.STRIPED,
            LineType.CONTINUOUS_LINE if lane == scenario.lanes - 1 else LineType.NONE,
        )
        network.add_lane(
            "start", "end",
            StraightLane(
                [lower, lane * scenario.lane_width],
                [upper, lane * scenario.lane_width],
                width=scenario.lane_width,
                line_types=line_types,
                speed_limit=config.vehicle.maximum_speed,
            ))
    return Road(network=network, np_random=rng, record_history=config.simulation.record_history)


def instantiate_vehicle(state: Vehicle, road: Road, config: ExperimentConfig):
    if state.kind is VehicleKind.CAV:
        native = PlatoonVehicle(road,
                                state.position,
                                state.heading,
                                state.speed,
                                target_speed=state.target_speed)
        native.configure(state.identifier, config)
    elif state.kind.is_background:
        native = HumanVehicle(road,
                              state.position,
                              state.heading,
                              state.speed,
                              target_speed=state.target_speed)
        native.configure(state.identifier, state.driver, config)
        native.timer = float(road.np_random.uniform(0, native.LANE_CHANGE_DELAY))
    else:
        native = AccidentObstacle(road, state.position, state.heading, 0.0)
        native.configure(state.identifier, config)
    native.kind = state.kind
    native.LENGTH = state.length
    native.WIDTH = state.width
    native.diagonal = float(np.hypot(state.length, state.width))
    if state.kind.is_background:
        native.WHEELBASE = state.length / 2
        native.DISTANCE_WANTED = state.driver.minimum_gap + state.length
    colors = {
        VehicleKind.TRUCK: (75, 110, 190),
        VehicleKind.SERVICE: (240, 180, 35),
        VehicleKind.DISABLED: (130, 130, 135),
        VehicleKind.CONE: (255, 125, 25),
        VehicleKind.BARRIER: (225, 175, 55),
        VehicleKind.DEBRIS: (120, 85, 60),
    }
    if state.kind in colors:
        native.color = colors[state.kind]
    native.render_shape = state.kind.value
    return native


def synchronize_population(world: World, config: ExperimentConfig) -> None:
    existing = {v.identifier: v for v in world.road.vehicles + world.road.objects}
    natives = [
        existing[v.identifier] if v.identifier in existing else instantiate_vehicle(
            v, world.road, config) for v in world.vehicles
    ]
    world.road.vehicles = [v for v in natives if not v.kind.is_static]
    world.road.objects = [v for v in natives if v.kind.is_static]


def vehicle_state(native) -> Vehicle:
    action = getattr(native, "action", {})
    return Vehicle(
        identifier=native.identifier,
        kind=native.kind,
        x=float(native.position[0]),
        y=float(native.position[1]),
        speed=float(native.speed),
        heading=float(native.heading),
        length=float(native.LENGTH),
        width=float(native.WIDTH),
        target_lane=int(getattr(native, "target_lane_index", native.lane_index)[2]),
        target_speed=float(getattr(native, "target_speed", 0.0)),
        acceleration=float(action.get("acceleration", 0.0)),
        steering=float(action.get("steering", 0.0)),
        crashed=bool(native.crashed),
        driver=native.driver,
    )


def synchronize_state(world: World) -> None:
    world.vehicles = [vehicle_state(v) for v in world.road.vehicles + world.road.objects]


def apply_maneuvers(world: World, actions: dict[int, Maneuver], config: ExperimentConfig) -> None:
    for identifier, action in actions.items():
        state = world.vehicle(identifier)
        action = Maneuver(action)
        if not legal_actions(state, world, config.vehicle)[action]:
            action = Maneuver.CRUISE
        set_target(state, action, config.control, config.vehicle)
        native = world.native_vehicle(identifier)
        native.target_speed = state.target_speed
        native.target_lane_index = (*native.lane_index[:2], state.target_lane)


def step_world(world: World,
               config: ExperimentConfig,
               actuations: dict[int, Actuation] | None = None,
               interference=None) -> None:
    world.road.act()
    dt = 1 / (config.scenario.frequency * config.simulation.substeps)
    if interference is not None:
        commands = {
            v.identifier: Actuation(v.action["acceleration"], v.action["steering"])
            for v in world.road.vehicles if v.kind.is_background
        }
        interference.apply(world, commands, dt)
        for identifier, command in commands.items():
            KinematicVehicle.act(world.native_vehicle(identifier), command.as_dict())
    if actuations is not None:
        for identifier, command in actuations.items():
            vehicle = world.native_vehicle(identifier)
            vehicle.target_speed = vehicle.speed
            KinematicVehicle.act(vehicle, command.as_dict())
    world.road.step(dt)
    world.time += dt
    synchronize_state(world)
