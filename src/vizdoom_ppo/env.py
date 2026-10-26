import gymnasium as gym
from gymnasium.wrappers import (
    FrameStackObservation,
    GrayscaleObservation,
    NormalizeReward,
    RecordEpisodeStatistics,
    ResizeObservation,
)

ENV_ID = "vizdoom.gymnasium_wrapper:VizdoomDefendCenter-v1"
WIDTH = 84
HEIGHT = 84
NUM_FRAMES = 4
FRAME_SKIP = 4


class ScreenOnly(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = env.observation_space["screen"]

    def observation(self, obs):
        return obs["screen"]


def make_env(render_mode=None, gamma=0.99):
    env = gym.make(ENV_ID, frame_skip=FRAME_SKIP, max_buttons_pressed=1, render_mode=render_mode)
    env = ScreenOnly(env)
    env = RecordEpisodeStatistics(env)
    env = NormalizeReward(env, gamma=gamma)
    env = GrayscaleObservation(env)
    env = ResizeObservation(env, (HEIGHT, WIDTH))
    env = FrameStackObservation(env, NUM_FRAMES)
    return env
