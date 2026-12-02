from copy import deepcopy
from typing import Optional, Type, TypeVar
from TRICOD.baselines.common.vec_env.base_vec_env import CloudpickleWrapper, VecEnv, VecEnvWrapper
from TRICOD.baselines.common.vec_env.dummy_vec_env import DummyVecEnv
from TRICOD.baselines.common.vec_env.stacked_observations import StackedObservations
from TRICOD.baselines.common.vec_env.subproc_vec_env import SubprocVecEnv
from TRICOD.baselines.common.vec_env.vec_check_nan import VecCheckNan
from TRICOD.baselines.common.vec_env.vec_extract_dict_obs import VecExtractDictObs
from TRICOD.baselines.common.vec_env.vec_frame_stack import VecFrameStack
from TRICOD.baselines.common.vec_env.vec_monitor import VecMonitor
from TRICOD.baselines.common.vec_env.vec_normalize import VecNormalize
from TRICOD.baselines.common.vec_env.vec_transpose import VecTransposeImage
from TRICOD.baselines.common.vec_env.vec_video_recorder import VecVideoRecorder

VecEnvWrapperT = TypeVar('VecEnvWrapperT', bound=VecEnvWrapper)


def unwrap_vec_wrapper(env: VecEnv,
                       vec_wrapper_class: Type[VecEnvWrapperT]) -> Optional[VecEnvWrapperT]:
    env_tmp = env
    while isinstance(env_tmp, VecEnvWrapper):
        if isinstance(env_tmp, vec_wrapper_class):
            return env_tmp
        env_tmp = env_tmp.venv
    return None


def unwrap_vec_normalize(env: VecEnv) -> Optional[VecNormalize]:
    return unwrap_vec_wrapper(env, VecNormalize)


def is_vecenv_wrapped(env: VecEnv, vec_wrapper_class: Type[VecEnvWrapper]) -> bool:
    return unwrap_vec_wrapper(env, vec_wrapper_class) is not None


def sync_envs_normalization(env: VecEnv, eval_env: VecEnv) -> None:
    (env_tmp, eval_env_tmp) = (env, eval_env)
    while isinstance(env_tmp, VecEnvWrapper):
        assert isinstance(
            eval_env_tmp, VecEnvWrapper
        ), f'Error while synchronizing normalization stats: expected the eval env to be a VecEnvWrapper but got {eval_env_tmp} instead. This is probably due to the training env not being wrapped the same way as the evaluation env. Training env type: {env_tmp}.'
        if isinstance(env_tmp, VecNormalize):
            assert isinstance(
                eval_env_tmp, VecNormalize
            ), f'Error while synchronizing normalization stats: expected the eval env to be a VecNormalize but got {eval_env_tmp} instead. This is probably due to the training env not being wrapped the same way as the evaluation env. Training env type: {env_tmp}.'
            if hasattr(env_tmp, 'obs_rms'):
                eval_env_tmp.obs_rms = deepcopy(env_tmp.obs_rms)
            eval_env_tmp.ret_rms = deepcopy(env_tmp.ret_rms)
        env_tmp = env_tmp.venv
        eval_env_tmp = eval_env_tmp.venv


__all__ = [
    'CloudpickleWrapper', 'VecEnv', 'VecEnvWrapper', 'DummyVecEnv', 'StackedObservations',
    'SubprocVecEnv', 'VecCheckNan', 'VecExtractDictObs', 'VecFrameStack', 'VecMonitor',
    'VecNormalize', 'VecTransposeImage', 'VecVideoRecorder', 'unwrap_vec_wrapper',
    'unwrap_vec_normalize', 'is_vecenv_wrapped', 'sync_envs_normalization'
]
