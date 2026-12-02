from typing import Any, Dict, List, Optional, Tuple, Type, Union
import numpy as np
import torch as th
from gymnasium import spaces
from TRICOD.baselines.common.distributions import Distribution
from TRICOD.baselines.common.policies import ActorCriticPolicy
from TRICOD.baselines.common.torch_layers import BaseFeaturesExtractor, CombinedExtractor, FlattenExtractor, MlpExtractor, NatureCNN
from TRICOD.baselines.common.type_aliases import Schedule
from TRICOD.baselines.common.utils import zip_strict
from torch import nn
from TRICOD.baselines.common.recurrent.type_aliases import RNNStates


class RecurrentActorCriticPolicy(ActorCriticPolicy):

    def __init__(self,
                 observation_space: spaces.Space,
                 action_space: spaces.Space,
                 lr_schedule: Schedule,
                 net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
                 activation_fn: Type[nn.Module] = nn.Tanh,
                 ortho_init: bool = True,
                 use_sde: bool = False,
                 log_std_init: float = 0.0,
                 full_std: bool = True,
                 use_expln: bool = False,
                 squash_output: bool = False,
                 features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,
                 features_extractor_kwargs: Optional[Dict[str, Any]] = None,
                 share_features_extractor: bool = True,
                 normalize_images: bool = True,
                 optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
                 optimizer_kwargs: Optional[Dict[str, Any]] = None,
                 lstm_hidden_size: int = 256,
                 n_lstm_layers: int = 1,
                 shared_lstm: bool = False,
                 enable_critic_lstm: bool = True,
                 lstm_kwargs: Optional[Dict[str, Any]] = None):
        self.lstm_output_dim = lstm_hidden_size
        super().__init__(observation_space, action_space, lr_schedule, net_arch, activation_fn,
                         ortho_init, use_sde, log_std_init, full_std, use_expln, squash_output,
                         features_extractor_class, features_extractor_kwargs,
                         share_features_extractor, normalize_images, optimizer_class,
                         optimizer_kwargs)
        self.lstm_kwargs = lstm_kwargs or {}
        self.shared_lstm = shared_lstm
        self.enable_critic_lstm = enable_critic_lstm
        self.lstm_actor = nn.LSTM(self.features_dim,
                                  lstm_hidden_size,
                                  num_layers=n_lstm_layers,
                                  **self.lstm_kwargs)
        self.lstm_hidden_state_shape = (n_lstm_layers, 1, lstm_hidden_size)
        self.critic = None
        self.lstm_critic = None
        assert not (self.shared_lstm and self.enable_critic_lstm
                    ), 'You must choose between shared LSTM, seperate or no LSTM for the critic.'
        assert not (self.shared_lstm and (not self.share_features_extractor)
                    ), 'If the features extractor is not shared, the LSTM cannot be shared.'
        if not (self.shared_lstm or self.enable_critic_lstm):
            self.critic = nn.Linear(self.features_dim, lstm_hidden_size)
        if self.enable_critic_lstm:
            self.lstm_critic = nn.LSTM(self.features_dim,
                                       lstm_hidden_size,
                                       num_layers=n_lstm_layers,
                                       **self.lstm_kwargs)
        self.optimizer = self.optimizer_class(self.parameters(),
                                              lr=lr_schedule(1),
                                              **self.optimizer_kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = MlpExtractor(self.lstm_output_dim,
                                          net_arch=self.net_arch,
                                          activation_fn=self.activation_fn,
                                          device=self.device)

    @staticmethod
    def _process_sequence(features: th.Tensor, lstm_states: Tuple[th.Tensor, th.Tensor],
                          episode_starts: th.Tensor, lstm: nn.LSTM) -> Tuple[th.Tensor, th.Tensor]:
        n_seq = lstm_states[0].shape[1]
        features_sequence = features.reshape((n_seq, -1, lstm.input_size)).swapaxes(0, 1)
        episode_starts = episode_starts.reshape((n_seq, -1)).swapaxes(0, 1)
        if th.all(episode_starts == 0.0):
            (lstm_output, lstm_states) = lstm(features_sequence, lstm_states)
            lstm_output = th.flatten(lstm_output.transpose(0, 1), start_dim=0, end_dim=1)
            return (lstm_output, lstm_states)
        lstm_output = []
        for (features, episode_start) in zip_strict(features_sequence, episode_starts):
            (hidden, lstm_states) = lstm(features.unsqueeze(dim=0),
                                         ((1.0 - episode_start).view(1, n_seq, 1) * lstm_states[0],
                                          (1.0 - episode_start).view(1, n_seq, 1) * lstm_states[1]))
            lstm_output += [hidden]
        lstm_output = th.flatten(th.cat(lstm_output).transpose(0, 1), start_dim=0, end_dim=1)
        return (lstm_output, lstm_states)

    def forward(self,
                obs: th.Tensor,
                lstm_states: RNNStates,
                episode_starts: th.Tensor,
                deterministic: bool = False) -> Tuple[th.Tensor, th.Tensor, th.Tensor, RNNStates]:
        features = self.extract_features(obs)
        if self.share_features_extractor:
            pi_features = vf_features = features
        else:
            (pi_features, vf_features) = features
        (latent_pi, lstm_states_pi) = self._process_sequence(pi_features, lstm_states.pi,
                                                             episode_starts, self.lstm_actor)
        if self.lstm_critic is not None:
            (latent_vf, lstm_states_vf) = self._process_sequence(vf_features, lstm_states.vf,
                                                                 episode_starts, self.lstm_critic)
        elif self.shared_lstm:
            latent_vf = latent_pi.detach()
            lstm_states_vf = (lstm_states_pi[0].detach(), lstm_states_pi[1].detach())
        else:
            latent_vf = self.critic(vf_features)
            lstm_states_vf = lstm_states_pi
        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)
        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        return (actions, values, log_prob, RNNStates(lstm_states_pi, lstm_states_vf))

    def get_distribution(self, obs: th.Tensor, lstm_states: Tuple[th.Tensor, th.Tensor],
                         episode_starts: th.Tensor) -> Tuple[Distribution, Tuple[th.Tensor, ...]]:
        features = super(ActorCriticPolicy, self).extract_features(obs, self.pi_features_extractor)
        (latent_pi, lstm_states) = self._process_sequence(features, lstm_states, episode_starts,
                                                          self.lstm_actor)
        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        return (self._get_action_dist_from_latent(latent_pi), lstm_states)

    def predict_values(self, obs: th.Tensor, lstm_states: Tuple[th.Tensor, th.Tensor],
                       episode_starts: th.Tensor) -> th.Tensor:
        features = super(ActorCriticPolicy, self).extract_features(obs, self.vf_features_extractor)
        if self.lstm_critic is not None:
            (latent_vf, lstm_states_vf) = self._process_sequence(features, lstm_states,
                                                                 episode_starts, self.lstm_critic)
        elif self.shared_lstm:
            (latent_pi, _) = self._process_sequence(features, lstm_states, episode_starts,
                                                    self.lstm_actor)
            latent_vf = latent_pi.detach()
        else:
            latent_vf = self.critic(features)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)
        return self.value_net(latent_vf)

    def evaluate_actions(self, obs: th.Tensor, actions: th.Tensor, lstm_states: RNNStates,
                         episode_starts: th.Tensor) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        features = self.extract_features(obs)
        if self.share_features_extractor:
            pi_features = vf_features = features
        else:
            (pi_features, vf_features) = features
        (latent_pi, _) = self._process_sequence(pi_features, lstm_states.pi, episode_starts,
                                                self.lstm_actor)
        if self.lstm_critic is not None:
            (latent_vf, _) = self._process_sequence(vf_features, lstm_states.vf, episode_starts,
                                                    self.lstm_critic)
        elif self.shared_lstm:
            latent_vf = latent_pi.detach()
        else:
            latent_vf = self.critic(vf_features)
        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        return (values, log_prob, distribution.entropy())

    def _predict(self,
                 observation: th.Tensor,
                 lstm_states: Tuple[th.Tensor, th.Tensor],
                 episode_starts: th.Tensor,
                 deterministic: bool = False) -> Tuple[th.Tensor, Tuple[th.Tensor, ...]]:
        (distribution, lstm_states) = self.get_distribution(observation, lstm_states,
                                                            episode_starts)
        return (distribution.get_actions(deterministic=deterministic), lstm_states)

    def predict(self,
                observation: Union[np.ndarray, Dict[str, np.ndarray]],
                state: Optional[Tuple[np.ndarray, ...]] = None,
                episode_start: Optional[np.ndarray] = None,
                deterministic: bool = False) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, ...]]]:
        self.set_training_mode(False)
        (observation, vectorized_env) = self.obs_to_tensor(observation)
        if isinstance(observation, dict):
            n_envs = observation[next(iter(observation.keys()))].shape[0]
        else:
            n_envs = observation.shape[0]
        if state is None:
            state = np.concatenate([np.zeros(self.lstm_hidden_state_shape) for _ in range(n_envs)],
                                   axis=1)
            state = (state, state)
        if episode_start is None:
            episode_start = np.array([False for _ in range(n_envs)])
        with th.no_grad():
            states = (th.tensor(state[0], dtype=th.float32, device=self.device),
                      th.tensor(state[1], dtype=th.float32, device=self.device))
            episode_starts = th.tensor(episode_start, dtype=th.float32, device=self.device)
            (actions, states) = self._predict(observation,
                                              lstm_states=states,
                                              episode_starts=episode_starts,
                                              deterministic=deterministic)
            states = (states[0].cpu().numpy(), states[1].cpu().numpy())
        actions = actions.cpu().numpy()
        if isinstance(self.action_space, spaces.Box):
            if self.squash_output:
                actions = self.unscale_action(actions)
            else:
                actions = np.clip(actions, self.action_space.low, self.action_space.high)
        if not vectorized_env:
            actions = actions.squeeze(axis=0)
        return (actions, states)


class RecurrentActorCriticCnnPolicy(RecurrentActorCriticPolicy):

    def __init__(self,
                 observation_space: spaces.Space,
                 action_space: spaces.Space,
                 lr_schedule: Schedule,
                 net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
                 activation_fn: Type[nn.Module] = nn.Tanh,
                 ortho_init: bool = True,
                 use_sde: bool = False,
                 log_std_init: float = 0.0,
                 full_std: bool = True,
                 use_expln: bool = False,
                 squash_output: bool = False,
                 features_extractor_class: Type[BaseFeaturesExtractor] = NatureCNN,
                 features_extractor_kwargs: Optional[Dict[str, Any]] = None,
                 share_features_extractor: bool = True,
                 normalize_images: bool = True,
                 optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
                 optimizer_kwargs: Optional[Dict[str, Any]] = None,
                 lstm_hidden_size: int = 256,
                 n_lstm_layers: int = 1,
                 shared_lstm: bool = False,
                 enable_critic_lstm: bool = True,
                 lstm_kwargs: Optional[Dict[str, Any]] = None):
        super().__init__(observation_space, action_space, lr_schedule, net_arch, activation_fn,
                         ortho_init, use_sde, log_std_init, full_std, use_expln, squash_output,
                         features_extractor_class, features_extractor_kwargs,
                         share_features_extractor, normalize_images, optimizer_class,
                         optimizer_kwargs, lstm_hidden_size, n_lstm_layers, shared_lstm,
                         enable_critic_lstm, lstm_kwargs)


class RecurrentMultiInputActorCriticPolicy(RecurrentActorCriticPolicy):

    def __init__(self,
                 observation_space: spaces.Space,
                 action_space: spaces.Space,
                 lr_schedule: Schedule,
                 net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
                 activation_fn: Type[nn.Module] = nn.Tanh,
                 ortho_init: bool = True,
                 use_sde: bool = False,
                 log_std_init: float = 0.0,
                 full_std: bool = True,
                 use_expln: bool = False,
                 squash_output: bool = False,
                 features_extractor_class: Type[BaseFeaturesExtractor] = CombinedExtractor,
                 features_extractor_kwargs: Optional[Dict[str, Any]] = None,
                 share_features_extractor: bool = True,
                 normalize_images: bool = True,
                 optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
                 optimizer_kwargs: Optional[Dict[str, Any]] = None,
                 lstm_hidden_size: int = 256,
                 n_lstm_layers: int = 1,
                 shared_lstm: bool = False,
                 enable_critic_lstm: bool = True,
                 lstm_kwargs: Optional[Dict[str, Any]] = None):
        super().__init__(observation_space, action_space, lr_schedule, net_arch, activation_fn,
                         ortho_init, use_sde, log_std_init, full_std, use_expln, squash_output,
                         features_extractor_class, features_extractor_kwargs,
                         share_features_extractor, normalize_images, optimizer_class,
                         optimizer_kwargs, lstm_hidden_size, n_lstm_layers, shared_lstm,
                         enable_critic_lstm, lstm_kwargs)
