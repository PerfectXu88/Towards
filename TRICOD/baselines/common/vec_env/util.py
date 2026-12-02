from collections import OrderedDict
from typing import Any, Dict, List, Tuple
import numpy as np
from gymnasium import spaces
from TRICOD.baselines.common.preprocessing import check_for_nested_spaces
from TRICOD.baselines.common.vec_env.base_vec_env import VecEnvObs


def copy_obs_dict(obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    assert isinstance(obs, OrderedDict), f"unexpected type for observations '{type(obs)}'"
    return OrderedDict([(k, np.copy(v)) for (k, v) in obs.items()])


def dict_to_obs(obs_space: spaces.Space, obs_dict: Dict[Any, np.ndarray]) -> VecEnvObs:
    if isinstance(obs_space, spaces.Dict):
        return obs_dict
    elif isinstance(obs_space, spaces.Tuple):
        assert len(obs_dict) == len(
            obs_space.spaces), 'size of observation does not match size of observation space'
        return tuple((obs_dict[i] for i in range(len(obs_space.spaces))))
    else:
        assert set(obs_dict.keys()) == {
            None
        }, 'multiple observation keys for unstructured observation space'
        return obs_dict[None]


def obs_space_info(
        obs_space: spaces.Space
) -> Tuple[List[str], Dict[Any, Tuple[int, ...]], Dict[Any, np.dtype]]:
    check_for_nested_spaces(obs_space)
    if isinstance(obs_space, spaces.Dict):
        subspaces = obs_space.spaces
    elif isinstance(obs_space, spaces.Tuple):
        subspaces = {i: space for (i, space) in enumerate(obs_space.spaces)}
    else:
        assert not hasattr(obs_space, 'spaces'), f"Unsupported structured space '{type(obs_space)}'"
        subspaces = {None: obs_space}
    keys = []
    shapes = {}
    dtypes = {}
    for (key, box) in subspaces.items():
        keys.append(key)
        shapes[key] = box.shape
        dtypes[key] = box.dtype
    return (keys, shapes, dtypes)
