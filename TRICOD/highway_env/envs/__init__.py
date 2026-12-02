from importlib import import_module

ENVIRONMENT_CLASSES = {
    "AbstractEnv": "common.abstract",
    "HighwayEnv": "highway_env",
    "HighwayEnvFast": "highway_env",
    "MergeEnv": "merge_env",
    "ExitEnv": "exit_env",
    "IntersectionEnv": "intersection_env",
    "MultiAgentIntersectionEnv": "intersection_env",
    "ContinuousIntersectionEnv": "intersection_env",
    "LaneKeepingEnv": "lane_keeping_env",
    "ParkingEnv": "parking_env",
    "ParkingEnvActionRepeat": "parking_env",
    "ParkingEnvParkedVehicles": "parking_env",
    "RacetrackEnv": "racetrack_env",
    "RoundaboutEnv": "roundabout_env",
    "TwoWayEnv": "two_way_env",
    "UTurnEnv": "u_turn_env",
}

__all__ = list(ENVIRONMENT_CLASSES)


def __getattr__(name):
    if name not in ENVIRONMENT_CLASSES:
        raise AttributeError(name)
    module = import_module(f"TRICOD.highway_env.envs.{ENVIRONMENT_CLASSES[name]}")
    return getattr(module, name)
