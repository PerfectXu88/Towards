import inspect
import warnings
from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Type, Union
import cloudpickle
import gymnasium as gym
import numpy as np
from gymnasium import spaces

VecEnvIndices = Union[None, int, Iterable[int]]
VecEnvObs = Union[np.ndarray, Dict[str, np.ndarray], Tuple[np.ndarray, ...]]
VecEnvStepReturn = Tuple[VecEnvObs, np.ndarray, np.ndarray, List[Dict]]


def tile_images(images_nhwc: Sequence[np.ndarray]) -> np.ndarray:
    img_nhwc = np.asarray(images_nhwc)
    (n_images, height, width, n_channels) = img_nhwc.shape
    new_height = int(np.ceil(np.sqrt(n_images)))
    new_width = int(np.ceil(float(n_images) / new_height))
    img_nhwc = np.array(
        list(img_nhwc) + [img_nhwc[0] * 0 for _ in range(n_images, new_height * new_width)])
    out_image = img_nhwc.reshape((new_height, new_width, height, width, n_channels))
    out_image = out_image.transpose(0, 2, 1, 3, 4)
    out_image = out_image.reshape((new_height * height, new_width * width, n_channels))
    return out_image


class VecEnv(ABC):

    def __init__(self, num_envs: int, observation_space: spaces.Space, action_space: spaces.Space):
        self.num_envs = num_envs
        self.observation_space = observation_space
        self.action_space = action_space
        self.reset_infos: List[Dict[str, Any]] = [{} for _ in range(num_envs)]
        self._seeds: List[Optional[int]] = [None for _ in range(num_envs)]
        self._options: List[Dict[str, Any]] = [{} for _ in range(num_envs)]
        try:
            render_modes = self.get_attr('render_mode')
        except AttributeError:
            warnings.warn(
                'The `render_mode` attribute is not defined in your environment. It will be set to None.'
            )
            render_modes = [None for _ in range(num_envs)]
        assert all((render_mode == render_modes[0] for render_mode in render_modes
                    )), 'render_mode mode should be the same for all environments'
        self.render_mode = render_modes[0]
        render_modes = []
        if self.render_mode is not None:
            if self.render_mode == 'rgb_array':
                render_modes = ['human', 'rgb_array']
            else:
                render_modes = [self.render_mode]
        self.metadata = {'render_modes': render_modes}

    def _reset_seeds(self) -> None:
        self._seeds = [None for _ in range(self.num_envs)]

    def _reset_options(self) -> None:
        self._options = [{} for _ in range(self.num_envs)]

    @abstractmethod
    def reset(self) -> VecEnvObs:
        raise NotImplementedError()

    @abstractmethod
    def step_async(self, actions: np.ndarray) -> None:
        raise NotImplementedError()

    @abstractmethod
    def step_wait(self) -> VecEnvStepReturn:
        raise NotImplementedError()

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError()

    @abstractmethod
    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> List[Any]:
        raise NotImplementedError()

    @abstractmethod
    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        raise NotImplementedError()

    @abstractmethod
    def env_method(self,
                   method_name: str,
                   *method_args,
                   indices: VecEnvIndices = None,
                   **method_kwargs) -> List[Any]:
        raise NotImplementedError()

    @abstractmethod
    def env_is_wrapped(self,
                       wrapper_class: Type[gym.Wrapper],
                       indices: VecEnvIndices = None) -> List[bool]:
        raise NotImplementedError()

    def step(self, actions: np.ndarray) -> VecEnvStepReturn:
        self.step_async(actions)
        return self.step_wait()

    def get_images(self) -> Sequence[Optional[np.ndarray]]:
        raise NotImplementedError

    def render(self, mode: Optional[str] = None) -> Optional[np.ndarray]:
        if mode == 'human' and self.render_mode != mode:
            if self.render_mode != 'rgb_array':
                warnings.warn(
                    f"You tried to render a VecEnv with mode='{mode}' but the render mode defined when initializing the environment must be 'human' or 'rgb_array', not '{self.render_mode}'."
                )
                return None
        elif mode and self.render_mode != mode:
            warnings.warn(
                f'Starting from gymnasium v0.26, render modes are determined during the initialization of the environment.\n                We allow to pass a mode argument to maintain a backwards compatible VecEnv API, but the mode ({mode})\n                has to be the same as the environment render mode ({self.render_mode}) which is not the case.'
            )
            return None
        mode = mode or self.render_mode
        if mode is None:
            warnings.warn(
                'You tried to call render() but no `render_mode` was passed to the env constructor.'
            )
            return None
        if self.render_mode == 'human':
            self.env_method('render')
            return None
        if mode == 'rgb_array' or mode == 'human':
            images = self.get_images()
            bigimg = tile_images(images)
            if mode == 'human':
                import cv2
                cv2.imshow('vecenv', bigimg[:, :, ::-1])
                cv2.waitKey(1)
            else:
                return bigimg
        else:
            self.env_method('render')
        return None

    def seed(self, seed: Optional[int] = None) -> Sequence[Union[None, int]]:
        if seed is None:
            seed = int(np.random.randint(0, np.iinfo(np.uint32).max, dtype=np.uint32))
        self._seeds = [seed + idx for idx in range(self.num_envs)]
        return self._seeds

    def set_options(self, options: Optional[Union[List[Dict], Dict]] = None) -> None:
        if options is None:
            options = {}
        if isinstance(options, dict):
            self._options = deepcopy([options] * self.num_envs)
        else:
            self._options = deepcopy(options)

    @property
    def unwrapped(self) -> 'VecEnv':
        if isinstance(self, VecEnvWrapper):
            return self.venv.unwrapped
        else:
            return self

    def getattr_depth_check(self, name: str, already_found: bool) -> Optional[str]:
        if hasattr(self, name) and already_found:
            return f'{type(self).__module__}.{type(self).__name__}'
        else:
            return None

    def _get_indices(self, indices: VecEnvIndices) -> Iterable[int]:
        if indices is None:
            indices = range(self.num_envs)
        elif isinstance(indices, int):
            indices = [indices]
        return indices


class VecEnvWrapper(VecEnv):

    def __init__(self,
                 venv: VecEnv,
                 observation_space: Optional[spaces.Space] = None,
                 action_space: Optional[spaces.Space] = None):
        self.venv = venv
        super().__init__(num_envs=venv.num_envs,
                         observation_space=observation_space or venv.observation_space,
                         action_space=action_space or venv.action_space)
        self.class_attributes = dict(inspect.getmembers(self.__class__))

    def step_async(self, actions: np.ndarray) -> None:
        self.venv.step_async(actions)

    @abstractmethod
    def reset(self) -> VecEnvObs:
        pass

    @abstractmethod
    def step_wait(self) -> VecEnvStepReturn:
        pass

    def seed(self, seed: Optional[int] = None) -> Sequence[Union[None, int]]:
        return self.venv.seed(seed)

    def set_options(self, options: Optional[Union[List[Dict], Dict]] = None) -> None:
        return self.venv.set_options(options)

    def close(self) -> None:
        return self.venv.close()

    def render(self, mode: Optional[str] = None) -> Optional[np.ndarray]:
        return self.venv.render(mode=mode)

    def get_images(self) -> Sequence[Optional[np.ndarray]]:
        return self.venv.get_images()

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> List[Any]:
        return self.venv.get_attr(attr_name, indices)

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        return self.venv.set_attr(attr_name, value, indices)

    def env_method(self,
                   method_name: str,
                   *method_args,
                   indices: VecEnvIndices = None,
                   **method_kwargs) -> List[Any]:
        return self.venv.env_method(method_name, *method_args, indices=indices, **method_kwargs)

    def env_is_wrapped(self,
                       wrapper_class: Type[gym.Wrapper],
                       indices: VecEnvIndices = None) -> List[bool]:
        return self.venv.env_is_wrapped(wrapper_class, indices=indices)

    def __getattr__(self, name: str) -> Any:
        blocked_class = self.getattr_depth_check(name, already_found=False)
        if blocked_class is not None:
            own_class = f'{type(self).__module__}.{type(self).__name__}'
            error_str = f'Error: Recursive attribute lookup for {name} from {own_class} is ambiguous and hides attribute from {blocked_class}'
            raise AttributeError(error_str)
        return self.getattr_recursive(name)

    def _get_all_attributes(self) -> Dict[str, Any]:
        all_attributes = self.__dict__.copy()
        all_attributes.update(self.class_attributes)
        return all_attributes

    def getattr_recursive(self, name: str) -> Any:
        all_attributes = self._get_all_attributes()
        if name in all_attributes:
            attr = getattr(self, name)
        elif hasattr(self.venv, 'getattr_recursive'):
            attr = self.venv.getattr_recursive(name)
        else:
            attr = getattr(self.venv, name)
        return attr

    def getattr_depth_check(self, name: str, already_found: bool) -> Optional[str]:
        all_attributes = self._get_all_attributes()
        if name in all_attributes and already_found:
            shadowed_wrapper_class: Optional[str] = f'{type(self).__module__}.{type(self).__name__}'
        elif name in all_attributes and (not already_found):
            shadowed_wrapper_class = self.venv.getattr_depth_check(name, True)
        else:
            shadowed_wrapper_class = self.venv.getattr_depth_check(name, already_found)
        return shadowed_wrapper_class


class CloudpickleWrapper:

    def __init__(self, var: Any):
        self.var = var

    def __getstate__(self) -> Any:
        return cloudpickle.dumps(self.var)

    def __setstate__(self, var: Any) -> None:
        self.var = cloudpickle.loads(var)
