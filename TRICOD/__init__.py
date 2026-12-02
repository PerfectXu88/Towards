from importlib import import_module

__all__ = ["ExperimentConfig", "PlatooningEnvironment", "TriCoD", "register_environments"]


def __getattr__(name):
    modules = {
        "ExperimentConfig": "TRICOD.platooning.config",
        "PlatooningEnvironment": "TRICOD.platooning.environment",
        "TriCoD": "TRICOD.platooning.decision.framework",
        "register_environments": "TRICOD.highway_env",
    }
    if name not in modules:
        raise AttributeError(name)
    return getattr(import_module(modules[name]), name)
