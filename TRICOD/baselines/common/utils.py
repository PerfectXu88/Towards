import glob
import os
import platform
import random
import re
from collections import deque
from itertools import zip_longest
from typing import Dict, Iterable, List, Optional, Tuple, Union
import cloudpickle
import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces
import TRICOD.baselines as sb3
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None
from TRICOD.baselines.common.logger import Logger, configure
from TRICOD.baselines.common.type_aliases import GymEnv, Schedule, TensorDict, TrainFreq, TrainFrequencyUnit


def set_random_seed(seed: int, using_cuda: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if using_cuda:
        th.backends.cudnn.deterministic = True
        th.backends.cudnn.benchmark = False


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    assert y_true.ndim == 1 and y_pred.ndim == 1
    var_y = np.var(y_true)
    return np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y


def update_learning_rate(optimizer: th.optim.Optimizer, learning_rate: float) -> None:
    for param_group in optimizer.param_groups:
        param_group['lr'] = learning_rate


def get_schedule_fn(value_schedule: Union[Schedule, float]) -> Schedule:
    if isinstance(value_schedule, (float, int)):
        value_schedule = constant_fn(float(value_schedule))
    else:
        assert callable(value_schedule)
    return lambda progress_remaining: float(value_schedule(progress_remaining))


def get_linear_fn(start: float, end: float, end_fraction: float) -> Schedule:

    def func(progress_remaining: float) -> float:
        if 1 - progress_remaining > end_fraction:
            return end
        else:
            return start + (1 - progress_remaining) * (end - start) / end_fraction

    return func


def constant_fn(val: float) -> Schedule:

    def func(_):
        return val

    return func


def get_device(device: Union[th.device, str] = 'auto') -> th.device:
    if device == 'auto':
        device = 'cuda'
    device = th.device(device)
    if device.type == th.device('cuda').type and (not th.cuda.is_available()):
        return th.device('cpu')
    return device


def get_latest_run_id(log_path: str = '', log_name: str = '') -> int:
    max_run_id = 0
    for path in glob.glob(os.path.join(log_path, f'{glob.escape(log_name)}_[0-9]*')):
        file_name = path.split(os.sep)[-1]
        ext = file_name.split('_')[-1]
        if log_name == '_'.join(file_name.split('_')[:-1]) and ext.isdigit() and (int(ext)
                                                                                  > max_run_id):
            max_run_id = int(ext)
    return max_run_id


def configure_logger(verbose: int = 0,
                     tensorboard_log: Optional[str] = None,
                     tb_log_name: str = '',
                     reset_num_timesteps: bool = True) -> Logger:
    (save_path, format_strings) = (None, ['stdout'])
    if tensorboard_log is not None and SummaryWriter is None:
        raise ImportError('Trying to log data to tensorboard but tensorboard is not installed.')
    if tensorboard_log is not None and SummaryWriter is not None:
        latest_run_id = get_latest_run_id(tensorboard_log, tb_log_name)
        if not reset_num_timesteps:
            latest_run_id -= 1
        save_path = os.path.join(tensorboard_log, f'{tb_log_name}_{latest_run_id + 1}')
        if verbose >= 1:
            format_strings = ['stdout', 'tensorboard']
        else:
            format_strings = ['tensorboard']
    elif verbose == 0:
        format_strings = ['']
    return configure(save_path, format_strings=format_strings)


def check_for_correct_spaces(env: GymEnv, observation_space: spaces.Space,
                             action_space: spaces.Space) -> None:
    if observation_space != env.observation_space:
        raise ValueError(
            f'Observation spaces do not match: {observation_space} != {env.observation_space}')
    if action_space != env.action_space:
        raise ValueError(f'Action spaces do not match: {action_space} != {env.action_space}')


def check_shape_equal(space1: spaces.Space, space2: spaces.Space) -> None:
    if isinstance(space1, spaces.Dict):
        assert isinstance(space2, spaces.Dict), 'spaces must be of the same type'
        assert space1.spaces.keys() == space2.spaces.keys(), 'spaces must have the same keys'
        for key in space1.spaces.keys():
            check_shape_equal(space1.spaces[key], space2.spaces[key])
    elif isinstance(space1, spaces.Box):
        assert space1.shape == space2.shape, 'spaces must have the same shape'


def is_vectorized_box_observation(observation: np.ndarray, observation_space: spaces.Box) -> bool:
    if observation.shape == observation_space.shape:
        return False
    elif observation.shape[1:] == observation_space.shape:
        return True
    else:
        raise ValueError(f'Error: Unexpected observation shape {observation.shape} for ' +
                         f'Box environment, please use {observation_space.shape} ' +
                         'or (n_env, {}) for the observation shape.'.format(', '.join(
                             map(str, observation_space.shape))))


def is_vectorized_discrete_observation(observation: Union[int, np.ndarray],
                                       observation_space: spaces.Discrete) -> bool:
    if isinstance(observation, int) or observation.shape == ():
        return False
    elif len(observation.shape) == 1:
        return True
    else:
        raise ValueError(
            f'Error: Unexpected observation shape {observation.shape} for ' +
            'Discrete environment, please use () or (n_env,) for the observation shape.')


def is_vectorized_multidiscrete_observation(observation: np.ndarray,
                                            observation_space: spaces.MultiDiscrete) -> bool:
    if observation.shape == (len(observation_space.nvec), ):
        return False
    elif len(observation.shape) == 2 and observation.shape[1] == len(observation_space.nvec):
        return True
    else:
        raise ValueError(
            f'Error: Unexpected observation shape {observation.shape} for MultiDiscrete ' +
            f'environment, please use ({len(observation_space.nvec)},) or ' +
            f'(n_env, {len(observation_space.nvec)}) for the observation shape.')


def is_vectorized_multibinary_observation(observation: np.ndarray,
                                          observation_space: spaces.MultiBinary) -> bool:
    if observation.shape == observation_space.shape:
        return False
    elif len(observation.shape) == len(
            observation_space.shape) + 1 and observation.shape[1:] == observation_space.shape:
        return True
    else:
        raise ValueError(
            f'Error: Unexpected observation shape {observation.shape} for MultiBinary ' +
            f'environment, please use {observation_space.shape} or ' +
            f'(n_env, {observation_space.n}) for the observation shape.')


def is_vectorized_dict_observation(observation: np.ndarray, observation_space: spaces.Dict) -> bool:
    all_non_vectorized = True
    for (key, subspace) in observation_space.spaces.items():
        if observation[key].shape != subspace.shape:
            all_non_vectorized = False
            break
    if all_non_vectorized:
        return False
    all_vectorized = True
    for (key, subspace) in observation_space.spaces.items():
        if observation[key].shape[1:] != subspace.shape:
            all_vectorized = False
            break
    if all_vectorized:
        return True
    else:
        error_msg = ''
        try:
            is_vectorized_observation(observation[key], observation_space.spaces[key])
        except ValueError as e:
            error_msg = f'{e}'
        raise ValueError(
            f'There seems to be a mix of vectorized and non-vectorized observations. Unexpected observation shape {observation[key].shape} for key {key} of type {observation_space.spaces[key]}. {error_msg}'
        )


def is_vectorized_observation(observation: Union[int, np.ndarray],
                              observation_space: spaces.Space) -> bool:
    is_vec_obs_func_dict = {
        spaces.Box: is_vectorized_box_observation,
        spaces.Discrete: is_vectorized_discrete_observation,
        spaces.MultiDiscrete: is_vectorized_multidiscrete_observation,
        spaces.MultiBinary: is_vectorized_multibinary_observation,
        spaces.Dict: is_vectorized_dict_observation
    }
    for (space_type, is_vec_obs_func) in is_vec_obs_func_dict.items():
        if isinstance(observation_space, space_type):
            return is_vec_obs_func(observation, observation_space)
    else:
        raise ValueError(
            f'Error: Cannot determine if the observation is vectorized with the space type {observation_space}.'
        )


def safe_mean(arr: Union[np.ndarray, list, deque]) -> float:
    return np.nan if len(arr) == 0 else float(np.mean(arr))


def get_parameters_by_name(model: th.nn.Module, included_names: Iterable[str]) -> List[th.Tensor]:
    return [
        param for (name, param) in model.state_dict().items()
        if any([key in name for key in included_names])
    ]


def zip_strict(*iterables: Iterable) -> Iterable:
    sentinel = object()
    for combo in zip_longest(*iterables, fillvalue=sentinel):
        if sentinel in combo:
            raise ValueError('Iterables have different lengths')
        yield combo


def polyak_update(params: Iterable[th.Tensor], target_params: Iterable[th.Tensor],
                  tau: float) -> None:
    with th.no_grad():
        for (param, target_param) in zip_strict(params, target_params):
            target_param.data.mul_(1 - tau)
            th.add(target_param.data, param.data, alpha=tau, out=target_param.data)


def obs_as_tensor(obs: Union[np.ndarray, Dict[str, np.ndarray]],
                  device: th.device) -> Union[th.Tensor, TensorDict]:
    if isinstance(obs, np.ndarray):
        return th.as_tensor(obs, device=device)
    elif isinstance(obs, dict):
        return {key: th.as_tensor(_obs, device=device) for (key, _obs) in obs.items()}
    else:
        raise Exception(f'Unrecognized type of observation {type(obs)}')


def should_collect_more_steps(train_freq: TrainFreq, num_collected_steps: int,
                              num_collected_episodes: int) -> bool:
    if train_freq.unit == TrainFrequencyUnit.STEP:
        return num_collected_steps < train_freq.frequency
    elif train_freq.unit == TrainFrequencyUnit.EPISODE:
        return num_collected_episodes < train_freq.frequency
    else:
        raise ValueError(
            f"The unit of the `train_freq` must be either TrainFrequencyUnit.STEP or TrainFrequencyUnit.EPISODE not '{train_freq.unit}'!"
        )


def get_system_info(print_info: bool = True) -> Tuple[Dict[str, str], str]:
    env_info = {
        'OS': re.sub('#(\\d)', '# \\1', f'{platform.platform()} {platform.version()}'),
        'Python': platform.python_version(),
        'Stable-Baselines3': sb3.__version__,
        'PyTorch': th.__version__,
        'GPU Enabled': str(th.cuda.is_available()),
        'Numpy': np.__version__,
        'Cloudpickle': cloudpickle.__version__,
        'Gymnasium': gym.__version__
    }
    try:
        import gym as openai_gym
        env_info.update({'OpenAI Gym': openai_gym.__version__})
    except ImportError:
        pass
    env_info_str = ''
    for (key, value) in env_info.items():
        env_info_str += f'- {key}: {value}\n'
    if print_info:
        print(env_info_str)
    return (env_info, env_info_str)
