from datetime import datetime
from functools import partial

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from vizdoom_ppo.buffer import RolloutBuffer
from vizdoom_ppo.checkpoint import MODEL_DIR, save_checkpoint
from vizdoom_ppo.env import HEIGHT, NUM_FRAMES, WIDTH, make_env
from vizdoom_ppo.model import ActorCriticCNN

# ハイパーパラメータ
NUM_ENVS = 32
TOTAL_STEPS = 20_000_000
ROLLOUT_INTERVAL = 128
LR = 0.0001
GAMMA = 0.99
LAMBDA = 0.95
CLIP_EPS = 0.2
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01
EPOCHS = 4
MINIBATCH_SIZE = 512
MAX_GRAD_NORM = 0.5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 並列ベクトル環境を作成
def make_vec_envs():
    return gym.vector.AsyncVectorEnv(
        [partial(make_env, gamma=GAMMA) for _ in range(NUM_ENVS)],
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

    # チェックポイントの保存先
    save_dir = MODEL_DIR / f"{datetime.now():%Y%m%d_%H%M%S}"
    save_dir.mkdir(parents=True, exist_ok=True)

    episode_returns = []
    episode_lengths = []

    steps = 0
    obs, _ = envs.reset()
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

            if "final_info" in info:
                ep = info["final_info"]["episode"]
                mask = info["final_info"]["_episode"]
                episode_returns.extend(ep["r"][mask].tolist())
                episode_lengths.extend(ep["l"][mask].tolist())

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

        # 統計をログに
        if episode_returns:
            writer.add_scalar("episode/mean_return", np.mean(episode_returns), steps)
            writer.add_scalar("episode/mean_length", np.mean(episode_lengths), steps)
            episode_returns.clear()
            episode_lengths.clear()

    pbar.close()
    save_checkpoint(save_dir / f"ckpt_{steps}.pt", model, optimizer, scheduler, steps)

    envs.close()
    writer.close()


if __name__ == "__main__":
    train()
