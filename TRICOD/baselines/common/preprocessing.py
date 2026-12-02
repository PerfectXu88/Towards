import warnings
from typing import Dict, Tuple, Union
import numpy as np
import torch as th
from gymnasium import spaces
from torch.nn import functional as F


def is_image_space_channels_first(observation_space: spaces.Box) -> bool:
    smallest_dimension = np.argmin(observation_space.shape).item()
    if smallest_dimension == 1:
        warnings.warn(
            'Treating image space as channels-last, while second dimension was smallest of the three.'
        )
    return smallest_dimension == 0


def is_image_space(observation_space: spaces.Space,
                   check_channels: bool = False,
                   normalized_image: bool = False) -> bool:
    check_dtype = check_bounds = not normalized_image
    if isinstance(observation_space, spaces.Box) and len(observation_space.shape) == 3:
        if check_dtype and observation_space.dtype != np.uint8:
            return False
        incorrect_bounds = np.any(observation_space.low != 0) or np.any(
            observation_space.high != 255)
        if check_bounds and incorrect_bounds:
            return False
        if not check_channels:
            return True
        if is_image_space_channels_first(observation_space):
            n_channels = observation_space.shape[0]
        else:
            n_channels = observation_space.shape[-1]
        return n_channels in [1, 3, 4]
    return False


def maybe_transpose(observation: np.ndarray, observation_space: spaces.Space) -> np.ndarray:
    from TRICOD.baselines.common.vec_env import VecTransposeImage
    if is_image_space(observation_space):
        if not (observation.shape == observation_space.shape
                or observation.shape[1:] == observation_space.shape):
            transpose_obs = VecTransposeImage.transpose_image(observation)
            if transpose_obs.shape == observation_space.shape or transpose_obs.shape[
                    1:] == observation_space.shape:
                observation = transpose_obs
    return observation


def preprocess_obs(obs: Union[th.Tensor, Dict[str, th.Tensor]],
                   observation_space: spaces.Space,
                   normalize_images: bool = True) -> Union[th.Tensor, Dict[str, th.Tensor]]:
    if isinstance(observation_space, spaces.Dict):
        assert isinstance(obs, Dict), f'Expected dict, got {type(obs)}'
        preprocessed_obs = {}
        for (key, _obs) in obs.items():
            preprocessed_obs[key] = preprocess_obs(_obs,
                                                   observation_space[key],
                                                   normalize_images=normalize_images)
        return preprocessed_obs
    assert isinstance(obs, th.Tensor), f'Expecting a torch Tensor, but got {type(obs)}'
    if isinstance(observation_space, spaces.Box):
        if normalize_images and is_image_space(observation_space):
            return obs.float() / 255.0
        return obs.float()
    elif isinstance(observation_space, spaces.Discrete):
        return F.one_hot(obs.long(), num_classes=int(observation_space.n)).float()
    elif isinstance(observation_space, spaces.MultiDiscrete):
        return th.cat([
            F.one_hot(obs_.long(), num_classes=int(observation_space.nvec[idx])).float()
            for (idx, obs_) in enumerate(th.split(obs.long(), 1, dim=1))
        ],
                      dim=-1).view(obs.shape[0], sum(observation_space.nvec))
    elif isinstance(observation_space, spaces.MultiBinary):
        return obs.float()
    else:
        raise NotImplementedError(f'Preprocessing not implemented for {observation_space}')


def get_obs_shape(
        observation_space: spaces.Space) -> Union[Tuple[int, ...], Dict[str, Tuple[int, ...]]]:
    if isinstance(observation_space, spaces.Box):
        return observation_space.shape
    elif isinstance(observation_space, spaces.Discrete):
        return (1, )
    elif isinstance(observation_space, spaces.MultiDiscrete):
        return (int(len(observation_space.nvec)), )
    elif isinstance(observation_space, spaces.MultiBinary):
        return observation_space.shape
    elif isinstance(observation_space, spaces.Dict):
        return {
            key: get_obs_shape(subspace)
            for (key, subspace) in observation_space.spaces.items()
        }
    else:
        raise NotImplementedError(f'{observation_space} observation space is not supported')


def get_flattened_obs_dim(observation_space: spaces.Space) -> int:
    if isinstance(observation_space, spaces.MultiDiscrete):
        return sum(observation_space.nvec)
    else:
        return spaces.utils.flatdim(observation_space)


def get_action_dim(action_space: spaces.Space) -> int:
    if isinstance(action_space, spaces.Box):
        return int(np.prod(action_space.shape))
    elif isinstance(action_space, spaces.Discrete):
        return 1
    elif isinstance(action_space, spaces.MultiDiscrete):
        return int(len(action_space.nvec))
    elif isinstance(action_space, spaces.MultiBinary):
        assert isinstance(
            action_space.n, int
        ), f'Multi-dimensional MultiBinary({action_space.n}) action space is not supported. You can flatten it instead.'
        return int(action_space.n)
    else:
        raise NotImplementedError(f'{action_space} action space is not supported')


def check_for_nested_spaces(obs_space: spaces.Space) -> None:
    if isinstance(obs_space, (spaces.Dict, spaces.Tuple)):
        sub_spaces = obs_space.spaces.values() if isinstance(obs_space,
                                                             spaces.Dict) else obs_space.spaces
        for sub_space in sub_spaces:
            if isinstance(sub_space, (spaces.Dict, spaces.Tuple)):
                raise NotImplementedError(
                    'Nested observation spaces are not supported (Tuple/Dict space inside Tuple/Dict space).'
                )
