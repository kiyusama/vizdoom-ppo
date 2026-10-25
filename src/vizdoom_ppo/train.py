import torch
import torch.nn as nn
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from pathlib import Path
from tqdm import tqdm
import gymnasium as gym
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gymnasium.wrappers import (
    FrameStackObservation,
    GrayscaleObservation,
    MaxAndSkipObservation,
    ResizeObservation,
)
from nes_py.wrappers import JoypadSpace

from vizdoom_ppo.model import ActorCriticCNN
from vizdoom_ppo.buffer import RolloutBuffer


WIDTH = 84
HEIGHT = 84
NUM_FRAMES = 4

# ハイパーパラメータ
SEED = 123
NUM_ENVS = 8
TOTAL_STEPS = 5000000
ROLLOUT_INTERVAL = 512
LR = 0.0001
GAMMA = 0.9
LAMBDA = 0.95
CLIP_EPS = 0.2
VALUE_COEF = 0.5
ENTROPY_COEF = 0.02
EPOCHS = 10
MINIBATCH_SIZE = 256
MAX_GRAD_NORM = 0.5
FRAME_SKIP = 4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_env():
    env = gym.make("SuperMarioBros-1-1-v0")
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = MaxAndSkipObservation(env, skip=FRAME_SKIP)
    env = GrayscaleObservation(env)
    env = ResizeObservation(env, (WIDTH, HEIGHT))
    env = FrameStackObservation(env, NUM_FRAMES)
    return env


# 並列ベクトル環境を作成
def make_vec_envs():
    return gym.vector.AsyncVectorEnv(
        [make_env for _ in range(NUM_ENVS)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )


def compute_gae(buffer, last_value):
    advantages = torch.zeros_like(buffer.values)
    rollout_size = len(buffer)
    gae = 0.0
    # 後ろから計算していく
    for t in reversed(range(rollout_size)):
        next_value = last_value if t == rollout_size - 1 else buffer.values[t + 1]
        # doneなら次状態の価値を0にする
        not_done = 1.0 - buffer.dones[t]

        delta = buffer.rewards[t] + GAMMA * next_value * not_done - buffer.values[t]
        gae = delta + GAMMA * LAMBDA * not_done * gae
        advantages[t] = gae

    returns = advantages + buffer.values  # criticの学習対象
    return advantages, returns


def update_model(model, optimizer, criterion, buffer, advantages, returns):
    # 現状Rollout x NumEnvなので平坦化
    obs = buffer.obs.flatten(0, 1)
    actions = buffer.actions.flatten(0, 1)
    old_log_probs = buffer.log_probs.flatten(0, 1)
    advantages = advantages.flatten(0, 1)
    returns = returns.flatten(0, 1)

    # advantageの正規化
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    batch_size = obs.shape[0]

    # ログ用の損失
    total_actor_loss = 0.0
    total_critic_loss = 0.0
    total_entropy = 0.0
    num_updates = 0

    # EPOCHS回のミニバッチ学習
    for _ in range(EPOCHS):
        indices = torch.randperm(batch_size)
        for start in range(0, batch_size, MINIBATCH_SIZE):
            mb = indices[start : start + MINIBATCH_SIZE]

            logits, values = model(obs[mb])
            dist = Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions[mb])
            entropy = dist.entropy().mean()
            values = values.squeeze(-1)

            # actorの損失
            ratio = torch.exp(new_log_probs - old_log_probs[mb])
            surr1 = ratio * advantages[mb]
            surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * advantages[mb]
            actor_loss = -torch.min(surr1, surr2).mean()

            # criticの損失
            critic_loss = criterion(values, returns[mb])

            loss = actor_loss + VALUE_COEF * critic_loss - ENTROPY_COEF * entropy

            # 更新
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()

            total_actor_loss += actor_loss.item()
            total_critic_loss += critic_loss.item()
            total_entropy += entropy.item()
            num_updates += 1

    return {
        "actor_loss": total_actor_loss / num_updates,
        "critic_loss": total_critic_loss / num_updates,
        "entropy": total_entropy / num_updates,
    }


def train():
    envs = make_vec_envs()
    act_dim = envs.single_action_space.n
    obs_shape = envs.single_observation_space.shape

    model = ActorCriticCNN(NUM_FRAMES, act_dim, WIDTH, HEIGHT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    buffer = RolloutBuffer(ROLLOUT_INTERVAL, NUM_ENVS, obs_shape, device)
    writer = SummaryWriter(log_dir="logs")

    # LRのスケジューラ
    num_updates = TOTAL_STEPS // (NUM_ENVS * ROLLOUT_INTERVAL)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=0.0,
        total_iters=num_updates,
    )

    # モデルの重み保存先
    save_dir = Path("models")
    save_dir.mkdir(exist_ok=True)

    steps = 0
    obs, _ = envs.reset(seed=SEED)
    pbar = tqdm(total=TOTAL_STEPS)
    while steps < TOTAL_STEPS:
        for step in range(ROLLOUT_INTERVAL):
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device) / 255.0

            # actionの選択
            with torch.no_grad():
                logits, value = model(obs_tensor)
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

            next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
            done = np.logical_or(terminated, truncated)

            # ステージクリアしたら表示
            if info["flag_get"].any():
                tqdm.write(f"CLEAR! step={steps}")
                torch.save(model.state_dict(), save_dir / f"model_elite_{steps}.pth")

            # bufferに保存
            buffer.add(
                step,
                obs_tensor,
                action,
                log_prob,
                value.squeeze(-1),
                torch.as_tensor(reward, dtype=torch.float32, device=device),
                torch.as_tensor(done, dtype=torch.float32, device=device),
            )

            obs = next_obs
            steps += NUM_ENVS
            pbar.update(NUM_ENVS)

        # 更新
        # 最後のvalueを出す
        with torch.no_grad():
            next_obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device) / 255.0
            _, last_value = model(next_obs_tensor)

        advantages, returns = compute_gae(buffer, last_value.squeeze(-1))
        losses = update_model(model, optimizer, criterion, buffer, advantages, returns)
        scheduler.step()  # 1更新ごとに LR を1段下げる

        # 学習の損失をログに
        writer.add_scalar("loss/actor", losses["actor_loss"], steps)
        writer.add_scalar("loss/critic", losses["critic_loss"], steps)
        writer.add_scalar("loss/entropy", losses["entropy"], steps)

    pbar.close()
    torch.save(model.state_dict(), save_dir / f"model_{steps}.pth")

    envs.close()
    writer.close()


if __name__ == "__main__":
    train()
