from importlib import import_module

__version__ = "2.3.2+tricod"
__all__ = ["A2C", "DQN", "PPO", "RecurrentPPO"]


def __getattr__(name):
    modules = {
        "A2C": "TRICOD.baselines.a2c.a2c",
        "DQN": "TRICOD.baselines.dqn.dqn",
        "PPO": "TRICOD.baselines.ppo.ppo",
        "RecurrentPPO": "TRICOD.baselines.recurrent_ppo.ppo_recurrent",
    }
    if name not in modules:
        raise AttributeError(name)
    return getattr(import_module(modules[name]), name)
