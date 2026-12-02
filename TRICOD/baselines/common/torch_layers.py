from typing import Dict, List, Tuple, Type, Union
import gymnasium as gym
import torch as th
from gymnasium import spaces
from torch import nn
from TRICOD.baselines.common.preprocessing import get_flattened_obs_dim, is_image_space
from TRICOD.baselines.common.type_aliases import TensorDict
from TRICOD.baselines.common.utils import get_device


class BaseFeaturesExtractor(nn.Module):

    def __init__(self, observation_space: gym.Space, features_dim: int = 0) -> None:
        super().__init__()
        assert features_dim > 0
        self._observation_space = observation_space
        self._features_dim = features_dim

    @property
    def features_dim(self) -> int:
        return self._features_dim


class FlattenExtractor(BaseFeaturesExtractor):

    def __init__(self, observation_space: gym.Space) -> None:
        super().__init__(observation_space, get_flattened_obs_dim(observation_space))
        self.flatten = nn.Flatten()

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.flatten(observations)


class NatureCNN(BaseFeaturesExtractor):

    def __init__(self,
                 observation_space: gym.Space,
                 features_dim: int = 512,
                 normalized_image: bool = False) -> None:
        assert isinstance(observation_space,
                          spaces.Box), ('NatureCNN must be used with a gym.spaces.Box ',
                                        f'observation space, not {observation_space}')
        super().__init__(observation_space, features_dim)
        assert is_image_space(
            observation_space, check_channels=False, normalized_image=normalized_image
        ), f'You should use NatureCNN only with images not with {observation_space}\n(you are probably using `CnnPolicy` instead of `MlpPolicy` or `MultiInputPolicy`)\nIf you are using a custom environment,\nplease check it using our env checker:\nhttps://stable-baselines3.readthedocs.io/en/master/common/env_checker.html.\nIf you are using `VecNormalize` or already normalized channel-first images you should pass `normalize_images=False`: \nhttps://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html'
        n_input_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0), nn.ReLU(), nn.Flatten())
        with th.no_grad():
            n_flatten = self.cnn(th.as_tensor(observation_space.sample()[None]).float()).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.linear(self.cnn(observations))


def create_mlp(input_dim: int,
               output_dim: int,
               net_arch: List[int],
               activation_fn: Type[nn.Module] = nn.ReLU,
               squash_output: bool = False,
               with_bias: bool = True) -> List[nn.Module]:
    if len(net_arch) > 0:
        modules = [nn.Linear(input_dim, net_arch[0], bias=with_bias), activation_fn()]
    else:
        modules = []
    for idx in range(len(net_arch) - 1):
        modules.append(nn.Linear(net_arch[idx], net_arch[idx + 1], bias=with_bias))
        modules.append(activation_fn())
    if output_dim > 0:
        last_layer_dim = net_arch[-1] if len(net_arch) > 0 else input_dim
        modules.append(nn.Linear(last_layer_dim, output_dim, bias=with_bias))
    if squash_output:
        modules.append(nn.Tanh())
    return modules


class MlpExtractor(nn.Module):

    def __init__(self,
                 feature_dim: int,
                 net_arch: Union[List[int], Dict[str, List[int]]],
                 activation_fn: Type[nn.Module],
                 device: Union[th.device, str] = 'auto') -> None:
        super().__init__()
        device = get_device(device)
        policy_net: List[nn.Module] = []
        value_net: List[nn.Module] = []
        last_layer_dim_pi = feature_dim
        last_layer_dim_vf = feature_dim
        if isinstance(net_arch, dict):
            pi_layers_dims = net_arch.get('pi', [])
            vf_layers_dims = net_arch.get('vf', [])
        else:
            pi_layers_dims = vf_layers_dims = net_arch
        for curr_layer_dim in pi_layers_dims:
            policy_net.append(nn.Linear(last_layer_dim_pi, curr_layer_dim))
            policy_net.append(activation_fn())
            last_layer_dim_pi = curr_layer_dim
        for curr_layer_dim in vf_layers_dims:
            value_net.append(nn.Linear(last_layer_dim_vf, curr_layer_dim))
            value_net.append(activation_fn())
            last_layer_dim_vf = curr_layer_dim
        self.latent_dim_pi = last_layer_dim_pi
        self.latent_dim_vf = last_layer_dim_vf
        self.policy_net = nn.Sequential(*policy_net).to(device)
        self.value_net = nn.Sequential(*value_net).to(device)

    def forward(self, features: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        return (self.forward_actor(features), self.forward_critic(features))

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        return self.value_net(features)


class CombinedExtractor(BaseFeaturesExtractor):

    def __init__(self,
                 observation_space: spaces.Dict,
                 cnn_output_dim: int = 256,
                 normalized_image: bool = False) -> None:
        super().__init__(observation_space, features_dim=1)
        extractors: Dict[str, nn.Module] = {}
        total_concat_size = 0
        for (key, subspace) in observation_space.spaces.items():
            if is_image_space(subspace, normalized_image=normalized_image):
                extractors[key] = NatureCNN(subspace,
                                            features_dim=cnn_output_dim,
                                            normalized_image=normalized_image)
                total_concat_size += cnn_output_dim
            else:
                extractors[key] = nn.Flatten()
                total_concat_size += get_flattened_obs_dim(subspace)
        self.extractors = nn.ModuleDict(extractors)
        self._features_dim = total_concat_size

    def forward(self, observations: TensorDict) -> th.Tensor:
        encoded_tensor_list = []
        for (key, extractor) in self.extractors.items():
            encoded_tensor_list.append(extractor(observations[key]))
        return th.cat(encoded_tensor_list, dim=1)


def get_actor_critic_arch(
        net_arch: Union[List[int], Dict[str, List[int]]]) -> Tuple[List[int], List[int]]:
    if isinstance(net_arch, list):
        (actor_arch, critic_arch) = (net_arch, net_arch)
    else:
        assert isinstance(net_arch,
                          dict), 'Error: the net_arch can only contain be a list of ints or a dict'
        assert 'pi' in net_arch, "Error: no key 'pi' was provided in net_arch for the actor network"
        assert 'qf' in net_arch, "Error: no key 'qf' was provided in net_arch for the critic network"
        (actor_arch, critic_arch) = (net_arch['pi'], net_arch['qf'])
    return (actor_arch, critic_arch)
