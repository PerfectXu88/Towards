import csv
import json
import math
from pathlib import Path

import numpy as np


class EpisodeRecorder:
    fields = (
        "time",
        "identifier",
        "kind",
        "x",
        "y",
        "speed",
        "heading",
        "lane",
        "target_lane",
        "acceleration",
        "steering",
        "crashed",
        "decision_mode",
        "coordination_phase",
        "transition_reasons",
        "recovery_progress",
        "risk_ttc",
        "risk_headway",
    )

    def __init__(self, directory: str | Path | None, stem: str, fps: int, video: bool = False):
        self.stream = None
        self.video = None
        if directory is None:
            return
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.stream = (directory / f"{stem}.csv").open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.stream, fieldnames=self.fields)
        self.writer.writeheader()
        if video:
            import imageio.v2 as imageio
            self.video = imageio.get_writer(directory / f"{stem}.mp4", fps=fps)

    def append(self, environment, mode: str, coordination=None) -> None:
        if self.stream is not None:
            for vehicle in environment.world.vehicles:
                self.writer.writerow({
                    "time":
                    environment.time,
                    "identifier":
                    vehicle.identifier,
                    "kind":
                    vehicle.kind.value,
                    "x":
                    vehicle.x,
                    "y":
                    vehicle.y,
                    "speed":
                    vehicle.speed,
                    "heading":
                    vehicle.heading,
                    "lane":
                    vehicle.lane(environment.world.lane_width),
                    "target_lane":
                    vehicle.target_lane,
                    "acceleration":
                    vehicle.acceleration,
                    "steering":
                    vehicle.steering,
                    "crashed":
                    vehicle.crashed,
                    "decision_mode":
                    mode,
                    "coordination_phase":
                    coordination.phase.value if coordination else "",
                    "transition_reasons":
                    "|".join(coordination.reasons) if coordination else "",
                    "recovery_progress":
                    coordination.recovery_progress if coordination else "",
                    "risk_ttc":
                    coordination.risk.minimum_ttc if coordination else "",
                    "risk_headway":
                    coordination.risk.minimum_headway if coordination else "",
                })
        if self.video is not None:
            self.video.append_data(environment.render())

    def close(self) -> None:
        if self.video is not None:
            self.video.close()
        if self.stream is not None:
            self.stream.close()


def json_value(value):
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return "Infinity" if value > 0 else "-Infinity" if value < 0 else None
    return value


def write_results(results: dict | list, path: str | Path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(json_value(results), indent=2, allow_nan=False),
                           encoding="utf-8")
