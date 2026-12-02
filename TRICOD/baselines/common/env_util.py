import os
from typing import Any, Callable, Dict, Optional, Type, Union
import gymnasium as gym
from TRICOD.baselines.common.monitor import Monitor
from TRICOD.baselines.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv
from TRICOD.baselines.common.vec_env.patch_gym import _patch_env


def unwrap_wrapper(env: gym.Env, wrapper_class: Type[gym.Wrapper]) -> Optional[gym.Wrapper]:
    env_tmp = env
    while isinstance(env_tmp, gym.Wrapper):
        if isinstance(env_tmp, wrapper_class):
            return env_tmp
        env_tmp = env_tmp.env
    return None


def is_wrapped(env: gym.Env, wrapper_class: Type[gym.Wrapper]) -> bool:
    return unwrap_wrapper(env, wrapper_class) is not None


def make_vec_env(env_id: Union[str, Callable[..., gym.Env]],
                 n_envs: int = 1,
                 seed: Optional[int] = None,
                 start_index: int = 0,
                 monitor_dir: Optional[str] = None,
                 wrapper_class: Optional[Callable[[gym.Env], gym.Env]] = None,
                 env_kwargs: Optional[Dict[str, Any]] = None,
                 vec_env_cls: Optional[Type[Union[DummyVecEnv, SubprocVecEnv]]] = None,
                 vec_env_kwargs: Optional[Dict[str, Any]] = None,
                 monitor_kwargs: Optional[Dict[str, Any]] = None,
                 wrapper_kwargs: Optional[Dict[str, Any]] = None) -> VecEnv:
    env_kwargs = env_kwargs or {}
    vec_env_kwargs = vec_env_kwargs or {}
    monitor_kwargs = monitor_kwargs or {}
    wrapper_kwargs = wrapper_kwargs or {}
    assert vec_env_kwargs is not None

    def make_env(rank: int) -> Callable[[], gym.Env]:

        def _init() -> gym.Env:
            assert monitor_kwargs is not None
            assert wrapper_kwargs is not None
            assert env_kwargs is not None
            if isinstance(env_id, str):
                kwargs = {'render_mode': 'rgb_array'}
                kwargs.update(env_kwargs)
                try:
                    env = gym.make(env_id, **kwargs)
                except TypeError:
                    env = gym.make(env_id, **env_kwargs)
            else:
                env = env_id(**env_kwargs)
                env = _patch_env(env)
            if seed is not None:
                env.action_space.seed(seed + rank)
            monitor_path = os.path.join(monitor_dir, str(rank)) if monitor_dir is not None else None
            if monitor_path is not None and monitor_dir is not None:
                os.makedirs(monitor_dir, exist_ok=True)
            env = Monitor(env, filename=monitor_path, **monitor_kwargs)
            if wrapper_class is not None:
                env = wrapper_class(env, **wrapper_kwargs)
            return env

        return _init

    if vec_env_cls is None:
        vec_env_cls = DummyVecEnv
    vec_env = vec_env_cls([make_env(i + start_index) for i in range(n_envs)], **vec_env_kwargs)
    vec_env.seed(seed)
    return vec_env
