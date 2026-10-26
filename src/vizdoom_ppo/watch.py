import torch
from gymnasium.wrappers import RecordVideo
from torch.distributions import Categorical

from vizdoom_ppo.checkpoint import latest_checkpoint
from vizdoom_ppo.env import FRAME_SKIP, HEIGHT, NUM_FRAMES, WIDTH, make_env
from vizdoom_ppo.model import ActorCriticCNN

EPISODES = 100
FPS = 35.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def watch():
    env = make_env(render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder="videos/",
        episode_trigger=lambda _: True,
        fps=round(FPS / FRAME_SKIP),
    )
    act_dim = env.action_space.n

    model = ActorCriticCNN(NUM_FRAMES, act_dim, WIDTH, HEIGHT).to(device)
    ckpt = torch.load(latest_checkpoint(), map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    for _ in range(EPISODES):
        obs, _ = env.reset()
        done = False
        while not done:
            obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device) / 255.0

            with torch.no_grad():
                logits, _ = model(obs_tensor.unsqueeze(0))
            dist = Categorical(logits=logits)
            action = dist.sample()

            obs, _, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated

    env.close()


if __name__ == "__main__":
    watch()
