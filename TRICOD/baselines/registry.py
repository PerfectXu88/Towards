from TRICOD.baselines import A2C, DQN, PPO, RecurrentPPO
from TRICOD.baselines.settings import BaselineSettings
from TRICOD.platooning.config import ExperimentConfig

ALGORITHMS = {"dqn": DQN, "a2c": A2C, "ppo": PPO, "recurrent_ppo": RecurrentPPO}


def create_baseline(name: str,
                    env,
                    config: ExperimentConfig,
                    settings: BaselineSettings,
                    seed: int,
                    device="cpu"):
    if name not in ALGORITHMS:
        raise ValueError(f"Unknown baseline: {name}")
    learning = config.learning
    common = {
        "env": env,
        "learning_rate": learning.learning_rate,
        "gamma": learning.discount,
        "seed": seed,
        "device": device,
        "verbose": 0,
    }
    hidden = list(config.network.hidden_sizes)
    if name == "dqn":
        return DQN(
            "MultiInputPolicy",
            **common,
            policy_kwargs={"net_arch": hidden},
            batch_size=learning.minibatch_size,
            buffer_size=settings.buffer_size,
            learning_starts=settings.learning_starts,
            train_freq=settings.train_frequency,
            gradient_steps=settings.gradient_steps,
            target_update_interval=settings.target_update_interval,
            exploration_fraction=settings.exploration_fraction,
            exploration_final_eps=settings.exploration_final_epsilon,
            max_grad_norm=settings.max_gradient_norm,
        )
    common.update(
        n_steps=learning.rollout_steps,
        gae_lambda=settings.gae_lambda,
        ent_coef=learning.entropy_weight,
        vf_coef=learning.value_weight,
        max_grad_norm=settings.max_gradient_norm,
        normalize_advantage=settings.normalize_advantage,
    )
    policy_kwargs = {"net_arch": {"pi": hidden, "vf": hidden}}
    if name == "a2c":
        return A2C("MultiInputPolicy", **common, policy_kwargs=policy_kwargs)
    common.update(batch_size=learning.minibatch_size,
                  n_epochs=settings.epochs,
                  clip_range=settings.clip_range)
    if name == "recurrent_ppo":
        policy_kwargs["lstm_hidden_size"] = settings.lstm_hidden_size
        return RecurrentPPO("MultiInputLstmPolicy", **common, policy_kwargs=policy_kwargs)
    return PPO("MultiInputPolicy", **common, policy_kwargs=policy_kwargs)
