import time
from pathlib import Path
import gymnasium as gym
import torch
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gymnasium.wrappers import (
    FrameStackObservation,
    GrayscaleObservation,
    MaxAndSkipObservation,
    ResizeObservation,
)
from nes_py.wrappers import JoypadSpace
from torch.distributions import Categorical

from vizdoom_ppo.model import ActorCriticCNN

WIDTH = 84
HEIGHT = 84
NUM_FRAMES = 4

SEED = 123
FRAME_SKIP = 4
EPISODES = 100
FPS = 60.0
STEP_DURATION = FRAME_SKIP / FPS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_env():
    env = gym.make("SuperMarioBros-1-1-v0", render_mode="human")
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = MaxAndSkipObservation(env, skip=FRAME_SKIP)
    env = GrayscaleObservation(env)
    env = ResizeObservation(env, (WIDTH, HEIGHT))
    env = FrameStackObservation(env, NUM_FRAMES)
    return env


def watch():
    env = make_env()
    act_dim = env.action_space.n

    model = ActorCriticCNN(NUM_FRAMES, act_dim, WIDTH, HEIGHT).to(device)
    model_path = Path("models/model_5001216.pth")
    model.load_state_dict(torch.load(model_path))
    model.eval()

    for _ in range(EPISODES):
        obs, _ = env.reset(seed=SEED)
        done = False
        while not done:
            obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device) / 255.0

            with torch.no_grad():
                logits, _ = model(obs_tensor.unsqueeze(0))
            dist = Categorical(logits=logits)
            action = dist.sample()

            obs, _, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated

            env.render()
            time.sleep(STEP_DURATION)

    env.close()


if __name__ == "__main__":
    watch()
