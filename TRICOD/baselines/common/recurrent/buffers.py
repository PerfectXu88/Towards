from functools import partial
from typing import Callable, Generator, Optional, Tuple, Union
import numpy as np
import torch as th
from gymnasium import spaces
from TRICOD.baselines.common.buffers import DictRolloutBuffer, RolloutBuffer
from TRICOD.baselines.common.vec_env import VecNormalize
from TRICOD.baselines.common.recurrent.type_aliases import RecurrentDictRolloutBufferSamples, RecurrentRolloutBufferSamples, RNNStates


def pad(seq_start_indices: np.ndarray,
        seq_end_indices: np.ndarray,
        device: th.device,
        tensor: np.ndarray,
        padding_value: float = 0.0) -> th.Tensor:
    seq = [
        th.tensor(tensor[start:end + 1], device=device)
        for (start, end) in zip(seq_start_indices, seq_end_indices)
    ]
    return th.nn.utils.rnn.pad_sequence(seq, batch_first=True, padding_value=padding_value)


def pad_and_flatten(seq_start_indices: np.ndarray,
                    seq_end_indices: np.ndarray,
                    device: th.device,
                    tensor: np.ndarray,
                    padding_value: float = 0.0) -> th.Tensor:
    return pad(seq_start_indices, seq_end_indices, device, tensor, padding_value).flatten()


def create_sequencers(episode_starts: np.ndarray, env_change: np.ndarray,
                      device: th.device) -> Tuple[np.ndarray, Callable, Callable]:
    seq_start = np.logical_or(episode_starts, env_change).flatten()
    seq_start[0] = True
    seq_start_indices = np.where(seq_start == True)[0]
    seq_end_indices = np.concatenate([(seq_start_indices - 1)[1:], np.array([len(episode_starts)])])
    local_pad = partial(pad, seq_start_indices, seq_end_indices, device)
    local_pad_and_flatten = partial(pad_and_flatten, seq_start_indices, seq_end_indices, device)
    return (seq_start_indices, local_pad, local_pad_and_flatten)


class RecurrentRolloutBuffer(RolloutBuffer):

    def __init__(self,
                 buffer_size: int,
                 observation_space: spaces.Space,
                 action_space: spaces.Space,
                 hidden_state_shape: Tuple[int, int, int, int],
                 device: Union[th.device, str] = 'auto',
                 gae_lambda: float = 1,
                 gamma: float = 0.99,
                 n_envs: int = 1):
        self.hidden_state_shape = hidden_state_shape
        (self.seq_start_indices, self.seq_end_indices) = (None, None)
        super().__init__(buffer_size, observation_space, action_space, device, gae_lambda, gamma,
                         n_envs)

    def reset(self):
        super().reset()
        self.hidden_states_pi = np.zeros(self.hidden_state_shape, dtype=np.float32)
        self.cell_states_pi = np.zeros(self.hidden_state_shape, dtype=np.float32)
        self.hidden_states_vf = np.zeros(self.hidden_state_shape, dtype=np.float32)
        self.cell_states_vf = np.zeros(self.hidden_state_shape, dtype=np.float32)

    def add(self, *args, lstm_states: RNNStates, **kwargs) -> None:
        self.hidden_states_pi[self.pos] = np.array(lstm_states.pi[0].cpu().numpy())
        self.cell_states_pi[self.pos] = np.array(lstm_states.pi[1].cpu().numpy())
        self.hidden_states_vf[self.pos] = np.array(lstm_states.vf[0].cpu().numpy())
        self.cell_states_vf[self.pos] = np.array(lstm_states.vf[1].cpu().numpy())
        super().add(*args, **kwargs)

    def get(self,
            batch_size: Optional[int] = None
            ) -> Generator[RecurrentRolloutBufferSamples, None, None]:
        assert self.full, 'Rollout buffer must be full before sampling from it'
        if not self.generator_ready:
            for tensor in [
                    'hidden_states_pi', 'cell_states_pi', 'hidden_states_vf', 'cell_states_vf'
            ]:
                self.__dict__[tensor] = self.__dict__[tensor].swapaxes(1, 2)
            for tensor in [
                    'observations', 'actions', 'values', 'log_probs', 'advantages', 'returns',
                    'hidden_states_pi', 'cell_states_pi', 'hidden_states_vf', 'cell_states_vf',
                    'episode_starts'
            ]:
                self.__dict__[tensor] = self.swap_and_flatten(self.__dict__[tensor])
            self.generator_ready = True
        if batch_size is None:
            batch_size = self.buffer_size * self.n_envs
        split_index = np.random.randint(self.buffer_size * self.n_envs)
        indices = np.arange(self.buffer_size * self.n_envs)
        indices = np.concatenate((indices[split_index:], indices[:split_index]))
        env_change = np.zeros(self.buffer_size * self.n_envs).reshape(self.buffer_size, self.n_envs)
        env_change[0, :] = 1.0
        env_change = self.swap_and_flatten(env_change)
        start_idx = 0
        while start_idx < self.buffer_size * self.n_envs:
            batch_inds = indices[start_idx:start_idx + batch_size]
            yield self._get_samples(batch_inds, env_change)
            start_idx += batch_size

    def _get_samples(self,
                     batch_inds: np.ndarray,
                     env_change: np.ndarray,
                     env: Optional[VecNormalize] = None) -> RecurrentRolloutBufferSamples:
        (self.seq_start_indices, self.pad,
         self.pad_and_flatten) = create_sequencers(self.episode_starts[batch_inds],
                                                   env_change[batch_inds], self.device)
        n_seq = len(self.seq_start_indices)
        max_length = self.pad(self.actions[batch_inds]).shape[1]
        padded_batch_size = n_seq * max_length
        lstm_states_pi = (self.hidden_states_pi[batch_inds][self.seq_start_indices].swapaxes(0, 1),
                          self.cell_states_pi[batch_inds][self.seq_start_indices].swapaxes(0, 1))
        lstm_states_vf = (self.hidden_states_vf[batch_inds][self.seq_start_indices].swapaxes(0, 1),
                          self.cell_states_vf[batch_inds][self.seq_start_indices].swapaxes(0, 1))
        lstm_states_pi = (self.to_torch(lstm_states_pi[0]).contiguous(),
                          self.to_torch(lstm_states_pi[1]).contiguous())
        lstm_states_vf = (self.to_torch(lstm_states_vf[0]).contiguous(),
                          self.to_torch(lstm_states_vf[1]).contiguous())
        return RecurrentRolloutBufferSamples(
            observations=self.pad(self.observations[batch_inds]).reshape(
                (padded_batch_size, *self.obs_shape)),
            actions=self.pad(self.actions[batch_inds]).reshape((padded_batch_size, ) +
                                                               self.actions.shape[1:]),
            old_values=self.pad_and_flatten(self.values[batch_inds]),
            old_log_prob=self.pad_and_flatten(self.log_probs[batch_inds]),
            advantages=self.pad_and_flatten(self.advantages[batch_inds]),
            returns=self.pad_and_flatten(self.returns[batch_inds]),
            lstm_states=RNNStates(lstm_states_pi, lstm_states_vf),
            episode_starts=self.pad_and_flatten(self.episode_starts[batch_inds]),
            mask=self.pad_and_flatten(np.ones_like(self.returns[batch_inds])))


class RecurrentDictRolloutBuffer(DictRolloutBuffer):

    def __init__(self,
                 buffer_size: int,
                 observation_space: spaces.Space,
                 action_space: spaces.Space,
                 hidden_state_shape: Tuple[int, int, int, int],
                 device: Union[th.device, str] = 'auto',
                 gae_lambda: float = 1,
                 gamma: float = 0.99,
                 n_envs: int = 1):
        self.hidden_state_shape = hidden_state_shape
        (self.seq_start_indices, self.seq_end_indices) = (None, None)
        super().__init__(buffer_size,
                         observation_space,
                         action_space,
                         device,
                         gae_lambda,
                         gamma,
                         n_envs=n_envs)

    def reset(self):
        super().reset()
        self.hidden_states_pi = np.zeros(self.hidden_state_shape, dtype=np.float32)
        self.cell_states_pi = np.zeros(self.hidden_state_shape, dtype=np.float32)
        self.hidden_states_vf = np.zeros(self.hidden_state_shape, dtype=np.float32)
        self.cell_states_vf = np.zeros(self.hidden_state_shape, dtype=np.float32)

    def add(self, *args, lstm_states: RNNStates, **kwargs) -> None:
        self.hidden_states_pi[self.pos] = np.array(lstm_states.pi[0].cpu().numpy())
        self.cell_states_pi[self.pos] = np.array(lstm_states.pi[1].cpu().numpy())
        self.hidden_states_vf[self.pos] = np.array(lstm_states.vf[0].cpu().numpy())
        self.cell_states_vf[self.pos] = np.array(lstm_states.vf[1].cpu().numpy())
        super().add(*args, **kwargs)

    def get(
        self,
        batch_size: Optional[int] = None
    ) -> Generator[RecurrentDictRolloutBufferSamples, None, None]:
        assert self.full, 'Rollout buffer must be full before sampling from it'
        if not self.generator_ready:
            for tensor in [
                    'hidden_states_pi', 'cell_states_pi', 'hidden_states_vf', 'cell_states_vf'
            ]:
                self.__dict__[tensor] = self.__dict__[tensor].swapaxes(1, 2)
            for (key, obs) in self.observations.items():
                self.observations[key] = self.swap_and_flatten(obs)
            for tensor in [
                    'actions', 'values', 'log_probs', 'advantages', 'returns', 'hidden_states_pi',
                    'cell_states_pi', 'hidden_states_vf', 'cell_states_vf', 'episode_starts'
            ]:
                self.__dict__[tensor] = self.swap_and_flatten(self.__dict__[tensor])
            self.generator_ready = True
        if batch_size is None:
            batch_size = self.buffer_size * self.n_envs
        split_index = np.random.randint(self.buffer_size * self.n_envs)
        indices = np.arange(self.buffer_size * self.n_envs)
        indices = np.concatenate((indices[split_index:], indices[:split_index]))
        env_change = np.zeros(self.buffer_size * self.n_envs).reshape(self.buffer_size, self.n_envs)
        env_change[0, :] = 1.0
        env_change = self.swap_and_flatten(env_change)
        start_idx = 0
        while start_idx < self.buffer_size * self.n_envs:
            batch_inds = indices[start_idx:start_idx + batch_size]
            yield self._get_samples(batch_inds, env_change)
            start_idx += batch_size

    def _get_samples(self,
                     batch_inds: np.ndarray,
                     env_change: np.ndarray,
                     env: Optional[VecNormalize] = None) -> RecurrentDictRolloutBufferSamples:
        (self.seq_start_indices, self.pad,
         self.pad_and_flatten) = create_sequencers(self.episode_starts[batch_inds],
                                                   env_change[batch_inds], self.device)
        n_seq = len(self.seq_start_indices)
        max_length = self.pad(self.actions[batch_inds]).shape[1]
        padded_batch_size = n_seq * max_length
        lstm_states_pi = (self.hidden_states_pi[batch_inds][self.seq_start_indices].swapaxes(0, 1),
                          self.cell_states_pi[batch_inds][self.seq_start_indices].swapaxes(0, 1))
        lstm_states_vf = (self.hidden_states_vf[batch_inds][self.seq_start_indices].swapaxes(0, 1),
                          self.cell_states_vf[batch_inds][self.seq_start_indices].swapaxes(0, 1))
        lstm_states_pi = (self.to_torch(lstm_states_pi[0]).contiguous(),
                          self.to_torch(lstm_states_pi[1]).contiguous())
        lstm_states_vf = (self.to_torch(lstm_states_vf[0]).contiguous(),
                          self.to_torch(lstm_states_vf[1]).contiguous())
        observations = {key: self.pad(obs[batch_inds]) for (key, obs) in self.observations.items()}
        observations = {
            key: obs.reshape((padded_batch_size, ) + self.obs_shape[key])
            for (key, obs) in observations.items()
        }
        return RecurrentDictRolloutBufferSamples(
            observations=observations,
            actions=self.pad(self.actions[batch_inds]).reshape((padded_batch_size, ) +
                                                               self.actions.shape[1:]),
            old_values=self.pad_and_flatten(self.values[batch_inds]),
            old_log_prob=self.pad_and_flatten(self.log_probs[batch_inds]),
            advantages=self.pad_and_flatten(self.advantages[batch_inds]),
            returns=self.pad_and_flatten(self.returns[batch_inds]),
            lstm_states=RNNStates(lstm_states_pi, lstm_states_vf),
            episode_starts=self.pad_and_flatten(self.episode_starts[batch_inds]),
            mask=self.pad_and_flatten(np.ones_like(self.returns[batch_inds])))
