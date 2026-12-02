from typing import Any, ClassVar, Dict, Optional, Type, TypeVar, Union
import torch as th
from gymnasium import spaces
from torch.nn import functional as F
from TRICOD.baselines.common.buffers import RolloutBuffer
from TRICOD.baselines.common.on_policy_algorithm import OnPolicyAlgorithm
from TRICOD.baselines.common.policies import ActorCriticCnnPolicy, ActorCriticPolicy, BasePolicy, MultiInputActorCriticPolicy
from TRICOD.baselines.common.type_aliases import GymEnv, MaybeCallback, Schedule
from TRICOD.baselines.common.utils import explained_variance

SelfA2C = TypeVar('SelfA2C', bound='A2C')


class A2C(OnPolicyAlgorithm):
    policy_aliases: ClassVar[Dict[str, Type[BasePolicy]]] = {
        'MlpPolicy': ActorCriticPolicy,
        'CnnPolicy': ActorCriticCnnPolicy,
        'MultiInputPolicy': MultiInputActorCriticPolicy
    }

    def __init__(self,
                 policy: Union[str, Type[ActorCriticPolicy]],
                 env: Union[GymEnv, str],
                 learning_rate: Union[float, Schedule] = 0.0007,
                 n_steps: int = 5,
                 gamma: float = 0.99,
                 gae_lambda: float = 1.0,
                 ent_coef: float = 0.0,
                 vf_coef: float = 0.5,
                 max_grad_norm: float = 0.5,
                 rms_prop_eps: float = 1e-05,
                 use_rms_prop: bool = True,
                 use_sde: bool = False,
                 sde_sample_freq: int = -1,
                 rollout_buffer_class: Optional[Type[RolloutBuffer]] = None,
                 rollout_buffer_kwargs: Optional[Dict[str, Any]] = None,
                 normalize_advantage: bool = False,
                 stats_window_size: int = 100,
                 tensorboard_log: Optional[str] = None,
                 policy_kwargs: Optional[Dict[str, Any]] = None,
                 verbose: int = 0,
                 seed: Optional[int] = None,
                 device: Union[th.device, str] = 'auto',
                 _init_setup_model: bool = True):
        super().__init__(policy,
                         env,
                         learning_rate=learning_rate,
                         n_steps=n_steps,
                         gamma=gamma,
                         gae_lambda=gae_lambda,
                         ent_coef=ent_coef,
                         vf_coef=vf_coef,
                         max_grad_norm=max_grad_norm,
                         use_sde=use_sde,
                         sde_sample_freq=sde_sample_freq,
                         rollout_buffer_class=rollout_buffer_class,
                         rollout_buffer_kwargs=rollout_buffer_kwargs,
                         stats_window_size=stats_window_size,
                         tensorboard_log=tensorboard_log,
                         policy_kwargs=policy_kwargs,
                         verbose=verbose,
                         device=device,
                         seed=seed,
                         _init_setup_model=False,
                         supported_action_spaces=(spaces.Box, spaces.Discrete, spaces.MultiDiscrete,
                                                  spaces.MultiBinary))
        self.normalize_advantage = normalize_advantage
        if use_rms_prop and 'optimizer_class' not in self.policy_kwargs:
            self.policy_kwargs['optimizer_class'] = th.optim.RMSprop
            self.policy_kwargs['optimizer_kwargs'] = dict(alpha=0.99,
                                                          eps=rms_prop_eps,
                                                          weight_decay=0)
        if _init_setup_model:
            self._setup_model()

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        for rollout_data in self.rollout_buffer.get(batch_size=None):
            actions = rollout_data.actions
            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.long().flatten()
            (values, log_prob,
             entropy) = self.policy.evaluate_actions(rollout_data.observations, actions)
            values = values.flatten()
            advantages = rollout_data.advantages
            if self.normalize_advantage:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-08)
            policy_loss = -(advantages * log_prob).mean()
            value_loss = F.mse_loss(rollout_data.returns, values)
            if entropy is None:
                entropy_loss = -th.mean(-log_prob)
            else:
                entropy_loss = -th.mean(entropy)
            loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        explained_var = explained_variance(self.rollout_buffer.values.flatten(),
                                           self.rollout_buffer.returns.flatten())
        self._n_updates += 1
        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')
        self.logger.record('train/explained_variance', explained_var)
        self.logger.record('train/entropy_loss', entropy_loss.item())
        self.logger.record('train/policy_loss', policy_loss.item())
        self.logger.record('train/value_loss', value_loss.item())
        if hasattr(self.policy, 'log_std'):
            self.logger.record('train/std', th.exp(self.policy.log_std).mean().item())

    def learn(self: SelfA2C,
              total_timesteps: int,
              callback: MaybeCallback = None,
              log_interval: int = 100,
              tb_log_name: str = 'A2C',
              reset_num_timesteps: bool = True,
              progress_bar: bool = False) -> SelfA2C:
        return super().learn(total_timesteps=total_timesteps,
                             callback=callback,
                             log_interval=log_interval,
                             tb_log_name=tb_log_name,
                             reset_num_timesteps=reset_num_timesteps,
                             progress_bar=progress_bar)
