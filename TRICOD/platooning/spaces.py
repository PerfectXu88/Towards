import numpy as np
from gymnasium import spaces

from TRICOD.highway_env.envs.common.action import ActionType
from TRICOD.highway_env.envs.common.observation import ObservationType
from TRICOD.platooning.actions import Maneuver, decode_joint, legal_actions
from TRICOD.platooning.observation import observe
from TRICOD.platooning.simulation import apply_maneuvers
from TRICOD.platooning.vehicles import PlatoonVehicle


class JointPlatoonAction(ActionType):

    def __init__(self, env, encoding: str = "quinary"):
        super().__init__(env)
        self.encoding = encoding

    @property
    def vehicle_class(self):
        return PlatoonVehicle

    def space(self):
        count = self.env.settings.scenario.platoon_size
        if self.encoding == "quinary":
            return spaces.Discrete(len(Maneuver)**count)
        return spaces.MultiDiscrete([len(Maneuver)] * count)

    def decode(self, action) -> tuple[Maneuver, ...]:
        if isinstance(action, (int, np.integer)):
            return decode_joint(int(action), self.env.settings.scenario.platoon_size)
        actions = tuple(Maneuver(int(value)) for value in action)
        if len(actions) != self.env.settings.scenario.platoon_size:
            raise ValueError("Each platoon member needs one maneuver")
        return actions

    def act(self, action) -> None:
        maneuvers = self.decode(action)
        apply_maneuvers(
            self.env.world, {
                vehicle.identifier: maneuver
                for vehicle, maneuver in zip(self.env.world.platoon, maneuvers)
            }, self.env.settings)

    def get_available_actions(self) -> np.ndarray:
        return np.stack([
            legal_actions(vehicle, self.env.world, self.env.settings.vehicle)
            for vehicle in self.env.world.platoon
        ])


class PlatoonObservation(ObservationType):

    def space(self):
        feature = spaces.Box(low=-np.inf, high=np.inf, shape=(5, ), dtype=np.float32)
        sequence = lambda: spaces.Sequence(feature, stack=True)
        count = self.env.settings.scenario.platoon_size
        return spaces.Dict({
            "local": spaces.Tuple(tuple(sequence() for _ in range(count))),
            "global": sequence(),
        })

    def observe(self):
        observation = observe(self.env.world, self.env.settings.observation)
        return {"local": observation.local, "global": observation.global_features}
