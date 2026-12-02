from gymnasium.envs.registration import register, registry


def register_environments():
    environments = {
        "highway-v0": ("highway_env", "HighwayEnv"),
        "highway-fast-v0": ("highway_env", "HighwayEnvFast"),
        "merge-v0": ("merge_env", "MergeEnv"),
        "exit-v0": ("exit_env", "ExitEnv"),
        "intersection-v0": ("intersection_env", "IntersectionEnv"),
        "intersection-continuous-v0": ("intersection_env", "ContinuousIntersectionEnv"),
        "intersection-multi-agent-v0": ("intersection_env", "MultiAgentIntersectionEnv"),
        "lane-keeping-v0": ("lane_keeping_env", "LaneKeepingEnv"),
        "parking-v0": ("parking_env", "ParkingEnv"),
        "parking-action-repeat-v0": ("parking_env", "ParkingEnvActionRepeat"),
        "parking-parked-v0": ("parking_env", "ParkingEnvParkedVehicles"),
        "racetrack-v0": ("racetrack_env", "RacetrackEnv"),
        "roundabout-v0": ("roundabout_env", "RoundaboutEnv"),
        "two-way-v0": ("two_way_env", "TwoWayEnv"),
        "u-turn-v0": ("u_turn_env", "UTurnEnv"),
    }
    for name, (module, environment) in environments.items():
        identifier = "TRICOD/" + name
        if identifier not in registry:
            register(identifier, entry_point=f"TRICOD.highway_env.envs.{module}:{environment}")
    for name, scenario in (
        ("platooning-v0", "human_interference"),
        ("human-interference-v0", "human_interference"),
        ("traffic-accident-v0", "traffic_accident"),
        ("flow-oscillation-v0", "flow_oscillation"),
    ):
        identifier = "TRICOD/" + name
        if identifier not in registry:
            register(identifier,
                     entry_point="TRICOD.platooning.environment:PlatooningEnvironment",
                     kwargs={"scenario": scenario})
