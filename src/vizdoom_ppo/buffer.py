import torch


class RolloutBuffer:
    def __init__(self, rollout_size, num_envs, obs_shape, device):
        self.obs = torch.zeros((rollout_size, num_envs) + tuple(obs_shape), device=device)
        self.actions = torch.zeros(rollout_size, num_envs, dtype=torch.long, device=device)
        self.log_probs = torch.zeros(rollout_size, num_envs, device=device)
        self.values = torch.zeros(rollout_size, num_envs, device=device)
        self.rewards = torch.zeros(rollout_size, num_envs, device=device)
        self.dones = torch.zeros(rollout_size, num_envs, device=device)

    def add(self, step, obs, action, log_prob, value, reward, done):
        self.obs[step] = obs
        self.actions[step] = action
        self.log_probs[step] = log_prob
        self.values[step] = value
        self.rewards[step] = reward
        self.dones[step] = done

    def __len__(self):
        return self.obs.shape[0]
