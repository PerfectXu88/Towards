import io
import pathlib
import sys
import time
import warnings
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar, Union
import numpy as np
import torch as th
from gymnasium import spaces
from TRICOD.baselines.common.base_class import BaseAlgorithm
from TRICOD.baselines.common.buffers import DictReplayBuffer, ReplayBuffer
from TRICOD.baselines.common.callbacks import BaseCallback
from TRICOD.baselines.common.noise import ActionNoise, VectorizedActionNoise
from TRICOD.baselines.common.policies import BasePolicy
from TRICOD.baselines.common.save_util import load_from_pkl, save_to_pkl
from TRICOD.baselines.common.type_aliases import GymEnv, MaybeCallback, RolloutReturn, Schedule, TrainFreq, TrainFrequencyUnit
from TRICOD.baselines.common.utils import safe_mean, should_collect_more_steps
from TRICOD.baselines.common.vec_env import VecEnv
from TRICOD.baselines.her.her_replay_buffer import HerReplayBuffer

SelfOffPolicyAlgorithm = TypeVar('SelfOffPolicyAlgorithm', bound='OffPolicyAlgorithm')


class OffPolicyAlgorithm(BaseAlgorithm):
    actor: th.nn.Module

    def __init__(self,
                 policy: Union[str, Type[BasePolicy]],
                 env: Union[GymEnv, str],
                 learning_rate: Union[float, Schedule],
                 buffer_size: int = 1000000,
                 learning_starts: int = 100,
                 batch_size: int = 256,
                 tau: float = 0.005,
                 gamma: float = 0.99,
                 train_freq: Union[int, Tuple[int, str]] = (1, 'step'),
                 gradient_steps: int = 1,
                 action_noise: Optional[ActionNoise] = None,
                 replay_buffer_class: Optional[Type[ReplayBuffer]] = None,
                 replay_buffer_kwargs: Optional[Dict[str, Any]] = None,
                 optimize_memory_usage: bool = False,
                 policy_kwargs: Optional[Dict[str, Any]] = None,
                 stats_window_size: int = 100,
                 tensorboard_log: Optional[str] = None,
                 verbose: int = 0,
                 device: Union[th.device, str] = 'auto',
                 support_multi_env: bool = False,
                 monitor_wrapper: bool = True,
                 seed: Optional[int] = None,
                 use_sde: bool = False,
                 sde_sample_freq: int = -1,
                 use_sde_at_warmup: bool = False,
                 sde_support: bool = True,
                 supported_action_spaces: Optional[Tuple[Type[spaces.Space], ...]] = None):
        super().__init__(policy=policy,
                         env=env,
                         learning_rate=learning_rate,
                         policy_kwargs=policy_kwargs,
                         stats_window_size=stats_window_size,
                         tensorboard_log=tensorboard_log,
                         verbose=verbose,
                         device=device,
                         support_multi_env=support_multi_env,
                         monitor_wrapper=monitor_wrapper,
                         seed=seed,
                         use_sde=use_sde,
                         sde_sample_freq=sde_sample_freq,
                         supported_action_spaces=supported_action_spaces)
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.tau = tau
        self.gamma = gamma
        self.gradient_steps = gradient_steps
        self.action_noise = action_noise
        self.optimize_memory_usage = optimize_memory_usage
        self.replay_buffer: Optional[ReplayBuffer] = None
        self.replay_buffer_class = replay_buffer_class
        self.replay_buffer_kwargs = replay_buffer_kwargs or {}
        self._episode_storage = None
        self.train_freq = train_freq
        if sde_support:
            self.policy_kwargs['use_sde'] = self.use_sde
        self.use_sde_at_warmup = use_sde_at_warmup

    def _convert_train_freq(self) -> None:
        if not isinstance(self.train_freq, TrainFreq):
            train_freq = self.train_freq
            if not isinstance(train_freq, tuple):
                train_freq = (train_freq, 'step')
            try:
                train_freq = (train_freq[0], TrainFrequencyUnit(train_freq[1]))
            except ValueError as e:
                raise ValueError(
                    f"The unit of the `train_freq` must be either 'step' or 'episode' not '{train_freq[1]}'!"
                ) from e
            if not isinstance(train_freq[0], int):
                raise ValueError(
                    f'The frequency of `train_freq` must be an integer and not {train_freq[0]}')
            self.train_freq = TrainFreq(*train_freq)

    def _setup_model(self) -> None:
        self._setup_lr_schedule()
        self.set_random_seed(self.seed)
        if self.replay_buffer_class is None:
            if isinstance(self.observation_space, spaces.Dict):
                self.replay_buffer_class = DictReplayBuffer
            else:
                self.replay_buffer_class = ReplayBuffer
        if self.replay_buffer is None:
            replay_buffer_kwargs = self.replay_buffer_kwargs.copy()
            if issubclass(self.replay_buffer_class, HerReplayBuffer):
                assert self.env is not None, 'You must pass an environment when using `HerReplayBuffer`'
                replay_buffer_kwargs['env'] = self.env
            self.replay_buffer = self.replay_buffer_class(
                self.buffer_size,
                self.observation_space,
                self.action_space,
                device=self.device,
                n_envs=self.n_envs,
                optimize_memory_usage=self.optimize_memory_usage,
                **replay_buffer_kwargs)
        self.policy = self.policy_class(self.observation_space, self.action_space, self.lr_schedule,
                                        **self.policy_kwargs)
        self.policy = self.policy.to(self.device)
        self._convert_train_freq()

    def save_replay_buffer(self, path: Union[str, pathlib.Path, io.BufferedIOBase]) -> None:
        assert self.replay_buffer is not None, 'The replay buffer is not defined'
        save_to_pkl(path, self.replay_buffer, self.verbose)

    def load_replay_buffer(self,
                           path: Union[str, pathlib.Path, io.BufferedIOBase],
                           truncate_last_traj: bool = True) -> None:
        self.replay_buffer = load_from_pkl(path, self.verbose)
        assert isinstance(self.replay_buffer,
                          ReplayBuffer), 'The replay buffer must inherit from ReplayBuffer class'
        if not hasattr(self.replay_buffer, 'handle_timeout_termination'):
            self.replay_buffer.handle_timeout_termination = False
            self.replay_buffer.timeouts = np.zeros_like(self.replay_buffer.dones)
        if isinstance(self.replay_buffer, HerReplayBuffer):
            assert self.env is not None, 'You must pass an environment at load time when using `HerReplayBuffer`'
            self.replay_buffer.set_env(self.env)
            if truncate_last_traj:
                self.replay_buffer.truncate_last_trajectory()
        self.replay_buffer.device = self.device

    def _setup_learn(self,
                     total_timesteps: int,
                     callback: MaybeCallback = None,
                     reset_num_timesteps: bool = True,
                     tb_log_name: str = 'run',
                     progress_bar: bool = False) -> Tuple[int, BaseCallback]:
        replay_buffer = self.replay_buffer
        truncate_last_traj = self.optimize_memory_usage and reset_num_timesteps and (
            replay_buffer is not None) and (replay_buffer.full or replay_buffer.pos > 0)
        if truncate_last_traj:
            warnings.warn(
                'The last trajectory in the replay buffer will be truncated, see https://github.com/DLR-RM/stable-baselines3/issues/46.You should use `reset_num_timesteps=False` or `optimize_memory_usage=False`to avoid that issue.'
            )
            assert replay_buffer is not None
            pos = (replay_buffer.pos - 1) % replay_buffer.buffer_size
            replay_buffer.dones[pos] = True
        assert self.env is not None, 'You must set the environment before calling _setup_learn()'
        if self.action_noise is not None and self.env.num_envs > 1 and (not isinstance(
                self.action_noise, VectorizedActionNoise)):
            self.action_noise = VectorizedActionNoise(self.action_noise, self.env.num_envs)
        return super()._setup_learn(total_timesteps, callback, reset_num_timesteps, tb_log_name,
                                    progress_bar)

    def learn(self: SelfOffPolicyAlgorithm,
              total_timesteps: int,
              callback: MaybeCallback = None,
              log_interval: int = 4,
              tb_log_name: str = 'run',
              reset_num_timesteps: bool = True,
              progress_bar: bool = False) -> SelfOffPolicyAlgorithm:
        (total_timesteps, callback) = self._setup_learn(total_timesteps, callback,
                                                        reset_num_timesteps, tb_log_name,
                                                        progress_bar)
        callback.on_training_start(locals(), globals())
        assert self.env is not None, 'You must set the environment before calling learn()'
        assert isinstance(self.train_freq, TrainFreq)
        while self.num_timesteps < total_timesteps:
            rollout = self.collect_rollouts(self.env,
                                            train_freq=self.train_freq,
                                            action_noise=self.action_noise,
                                            callback=callback,
                                            learning_starts=self.learning_starts,
                                            replay_buffer=self.replay_buffer,
                                            log_interval=log_interval)
            if not rollout.continue_training:
                break
            if self.num_timesteps > 0 and self.num_timesteps > self.learning_starts:
                gradient_steps = self.gradient_steps if self.gradient_steps >= 0 else rollout.episode_timesteps
                if gradient_steps > 0:
                    self.train(batch_size=self.batch_size, gradient_steps=gradient_steps)
        callback.on_training_end()
        return self

    def train(self, gradient_steps: int, batch_size: int) -> None:
        raise NotImplementedError()

    def _sample_action(self,
                       learning_starts: int,
                       action_noise: Optional[ActionNoise] = None,
                       n_envs: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        if self.num_timesteps < learning_starts and (not (self.use_sde and self.use_sde_at_warmup)):
            unscaled_action = np.array([self.action_space.sample() for _ in range(n_envs)])
        else:
            assert self._last_obs is not None, 'self._last_obs was not set'
            (unscaled_action, _) = self.predict(self._last_obs, deterministic=False)
        if isinstance(self.action_space, spaces.Box):
            scaled_action = self.policy.scale_action(unscaled_action)
            if action_noise is not None:
                scaled_action = np.clip(scaled_action + action_noise(), -1, 1)
            buffer_action = scaled_action
            action = self.policy.unscale_action(scaled_action)
        else:
            buffer_action = unscaled_action
            action = buffer_action
        return (action, buffer_action)

    def _dump_logs(self) -> None:
        assert self.ep_info_buffer is not None
        assert self.ep_success_buffer is not None
        time_elapsed = max((time.time_ns() - self.start_time) / 1000000000.0,
                           sys.float_info.epsilon)
        fps = int((self.num_timesteps - self._num_timesteps_at_start) / time_elapsed)
        self.logger.record('time/episodes', self._episode_num, exclude='tensorboard')
        if len(self.ep_info_buffer) > 0 and len(self.ep_info_buffer[0]) > 0:
            self.logger.record('rollout/ep_rew_mean',
                               safe_mean([ep_info['r'] for ep_info in self.ep_info_buffer]))
            self.logger.record('rollout/ep_len_mean',
                               safe_mean([ep_info['l'] for ep_info in self.ep_info_buffer]))
        self.logger.record('time/fps', fps)
        self.logger.record('time/time_elapsed', int(time_elapsed), exclude='tensorboard')
        self.logger.record('time/total_timesteps', self.num_timesteps, exclude='tensorboard')
        if self.use_sde:
            self.logger.record('train/std', self.actor.get_std().mean().item())
        if len(self.ep_success_buffer) > 0:
            self.logger.record('rollout/success_rate', safe_mean(self.ep_success_buffer))
        self.logger.dump(step=self.num_timesteps)

    def _on_step(self) -> None:
        pass

    def _store_transition(self, replay_buffer: ReplayBuffer, buffer_action: np.ndarray,
                          new_obs: Union[np.ndarray, Dict[str, np.ndarray]], reward: np.ndarray,
                          dones: np.ndarray, infos: List[Dict[str, Any]]) -> None:
        if self._vec_normalize_env is not None:
            new_obs_ = self._vec_normalize_env.get_original_obs()
            reward_ = self._vec_normalize_env.get_original_reward()
        else:
            (self._last_original_obs, new_obs_, reward_) = (self._last_obs, new_obs, reward)
        next_obs = deepcopy(new_obs_)
        for (i, done) in enumerate(dones):
            if done and infos[i].get('terminal_observation') is not None:
                if isinstance(next_obs, dict):
                    next_obs_ = infos[i]['terminal_observation']
                    if self._vec_normalize_env is not None:
                        next_obs_ = self._vec_normalize_env.unnormalize_obs(next_obs_)
                    for key in next_obs.keys():
                        next_obs[key][i] = next_obs_[key]
                else:
                    next_obs[i] = infos[i]['terminal_observation']
                    if self._vec_normalize_env is not None:
                        next_obs[i] = self._vec_normalize_env.unnormalize_obs(next_obs[i, :])
        replay_buffer.add(self._last_original_obs, next_obs, buffer_action, reward_, dones, infos)
        self._last_obs = new_obs
        if self._vec_normalize_env is not None:
            self._last_original_obs = new_obs_

    def collect_rollouts(self,
                         env: VecEnv,
                         callback: BaseCallback,
                         train_freq: TrainFreq,
                         replay_buffer: ReplayBuffer,
                         action_noise: Optional[ActionNoise] = None,
                         learning_starts: int = 0,
                         log_interval: Optional[int] = None) -> RolloutReturn:
        self.policy.set_training_mode(False)
        (num_collected_steps, num_collected_episodes) = (0, 0)
        assert isinstance(env, VecEnv), 'You must pass a VecEnv'
        assert train_freq.frequency > 0, 'Should at least collect one step or episode.'
        if env.num_envs > 1:
            assert train_freq.unit == TrainFrequencyUnit.STEP, 'You must use only one env when doing episodic training.'
        if self.use_sde:
            self.actor.reset_noise(env.num_envs)
        callback.on_rollout_start()
        continue_training = True
        while should_collect_more_steps(train_freq, num_collected_steps, num_collected_episodes):
            if self.use_sde and self.sde_sample_freq > 0 and (num_collected_steps %
                                                              self.sde_sample_freq == 0):
                self.actor.reset_noise(env.num_envs)
            (actions, buffer_actions) = self._sample_action(learning_starts, action_noise,
                                                            env.num_envs)
            (new_obs, rewards, dones, infos) = env.step(actions)
            self.num_timesteps += env.num_envs
            num_collected_steps += 1
            callback.update_locals(locals())
            if not callback.on_step():
                return RolloutReturn(num_collected_steps * env.num_envs,
                                     num_collected_episodes,
                                     continue_training=False)
            self._update_info_buffer(infos, dones)
            self._store_transition(replay_buffer, buffer_actions, new_obs, rewards, dones, infos)
            self._update_current_progress_remaining(self.num_timesteps, self._total_timesteps)
            self._on_step()
            for (idx, done) in enumerate(dones):
                if done:
                    num_collected_episodes += 1
                    self._episode_num += 1
                    if action_noise is not None:
                        kwargs = dict(indices=[idx]) if env.num_envs > 1 else {}
                        action_noise.reset(**kwargs)
                    if log_interval is not None and self._episode_num % log_interval == 0:
                        self._dump_logs()
        callback.on_rollout_end()
        return RolloutReturn(num_collected_steps * env.num_envs, num_collected_episodes,
                             continue_training)
