from pathlib import Path
from typing import Callable

from TRICOD.baselines.common.vec_env.base_vec_env import VecEnv, VecEnvWrapper


class VecVideoRecorder(VecEnvWrapper):

    def __init__(self,
                 venv: VecEnv,
                 video_folder: str,
                 record_video_trigger: Callable[[int], bool],
                 video_length: int = 200,
                 name_prefix: str = "rl-video"):
        super().__init__(venv)
        if venv.render_mode != "rgb_array":
            raise ValueError("Video recording requires rgb_array rendering")
        self.video_folder = Path(video_folder)
        self.video_folder.mkdir(parents=True, exist_ok=True)
        self.record_video_trigger = record_video_trigger
        self.video_length = video_length
        self.name_prefix = name_prefix
        self.step_id = 0
        self.recorded_frames = 0
        self.recording = False
        self.writer = None

    def reset(self):
        observation = self.venv.reset()
        if self.record_video_trigger(self.step_id):
            self.start_video_recorder()
        return observation

    def start_video_recorder(self):
        import imageio.v2 as imageio
        self.close_video_recorder()
        path = self.video_folder / f"{self.name_prefix}-step-{self.step_id}.mp4"
        fps = self.venv.get_attr("metadata")[0].get("render_fps", 15)
        self.writer = imageio.get_writer(path, fps=fps)
        self.recording = True
        self.recorded_frames = 0
        self._capture_frame()

    def _capture_frame(self):
        frame = self.venv.render()
        if frame is not None:
            self.writer.append_data(frame)
            self.recorded_frames += 1

    def step_wait(self):
        transition = self.venv.step_wait()
        self.step_id += 1
        if self.recording:
            self._capture_frame()
            if self.recorded_frames >= self.video_length:
                self.close_video_recorder()
        elif self.record_video_trigger(self.step_id):
            self.start_video_recorder()
        return transition

    def close_video_recorder(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        self.recording = False

    def close(self):
        try:
            self.close_video_recorder()
        finally:
            self.venv.close()
