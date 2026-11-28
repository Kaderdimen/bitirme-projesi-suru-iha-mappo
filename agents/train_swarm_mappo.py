import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
import matplotlib.pyplot as plt
from envs.swarm_uav_env import SwarmUAVEnv

class MAPPOActorCritic(nn.Module):
    def __init__(self, obs_dim, state_dim, act_dim):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, act_dim), nn.Tanh()
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.8))

        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256), nn.Tanh(),
            nn.Linear(256, 128), nn.Tanh(),
            nn.Linear(128, 1)
        )

    def get_action(self, obs):
        mean = self.actor(obs)
        std = torch.exp(self.log_std)
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob

    def evaluate(self, obs, state, action):
        mean = self.actor(obs)
        std = torch.exp(self.log_std)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(state).squeeze(-1)
        return log_prob, entropy, value

def train():
    env = SwarmUAVEnv(num_uavs=3, num_obstacles=6, max_steps=400)
    obs_dim = env.observation_space("uav_0").shape[0]
    state_dim = obs_dim * 3
    act_dim = env.action_space("uav_0").shape[0]

    model = MAPPOActorCritic(obs_dim, state_dim, act_dim)
    if os.path.exists("./results/swarm_mappo_actor.pt"):
        model.actor.load_state_dict(torch.load("./results/swarm_mappo_actor.pt"))
        print("Onceki egitilmis aktor agirliklari yuklendi, uzerine egitim devam ediyor...")

    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)

    total_episodes = 3000
    batch_episodes = 10
    gamma, gae_lambda, clip_eps = 0.99, 0.95, 0.2
    reward_history, cov_history, col_history = [], [], []
    buf_obs, buf_states, buf_acts, buf_logps, buf_adv, buf_ret = [], [], [], [], [], []

    for ep in range(1, total_episodes + 1):
        obs_dict, _ = env.reset(seed=ep + 5000)
        ep_obs, ep_states, ep_acts, ep_logps, ep_rews, ep_vals = [], [], [], [], [], []
        ep_reward = 0.0
        final_cov, final_col = 0.0, 0

        while env.agents:
            agents = env.agents[:]
            obs_arr = np.stack([obs_dict[a] for a in agents])
            global_state = obs_arr.flatten()
            state_arr = np.tile(global_state, (len(agents), 1))

            obs_t = torch.tensor(obs_arr, dtype=torch.float32)
            state_t = torch.tensor(state_arr, dtype=torch.float32)

            with torch.no_grad():
                acts_t, logps_t = model.get_action(obs_t)
                vals_t = model.critic(state_t).squeeze(-1)

            actions = {a: acts_t[i].numpy() for i, a in enumerate(agents)}
            next_obs_dict, rews_dict, terms, truncs, infos = env.step(actions)

            ep_obs.append(obs_arr)
            ep_states.append(state_arr)
            ep_acts.append(acts_t.numpy())
            ep_logps.append(logps_t.numpy())
            ep_rews.append(np.array([rews_dict[a] for a in agents], dtype=np.float32))
            ep_vals.append(vals_t.numpy())

            ep_reward += sum(rews_dict.values())
            final_cov = infos[agents[0]]["coverage"]
            final_col = infos[agents[0]]["collisions"]
            obs_dict = next_obs_dict

        T = len(ep_rews)
        advantages = np.zeros((T, 3), dtype=np.float32)
        last_gae = np.zeros(3, dtype=np.float32)
        for t in reversed(range(T)):
            next_val = ep_vals[t + 1] if t + 1 < T else np.zeros(3, dtype=np.float32)
            delta = ep_rews[t] + gamma * next_val - ep_vals[t]
            last_gae = delta + gamma * gae_lambda * last_gae
            advantages[t] = last_gae
        returns = advantages + np.array(ep_vals)

        buf_obs.append(np.concatenate(ep_obs))
        buf_states.append(np.concatenate(ep_states))
        buf_acts.append(np.concatenate(ep_acts))
        buf_logps.append(np.concatenate(ep_logps))
        buf_adv.append(advantages.flatten())
        buf_ret.append(returns.flatten())

        reward_history.append(ep_reward)
        cov_history.append(final_cov * 100.0)
        col_history.append(final_col)

        if ep % batch_episodes == 0:
            b_obs = torch.tensor(np.concatenate(buf_obs), dtype=torch.float32)
            b_states = torch.tensor(np.concatenate(buf_states), dtype=torch.float32)
            b_acts = torch.tensor(np.concatenate(buf_acts), dtype=torch.float32)
            b_old_logps = torch.tensor(np.concatenate(buf_logps), dtype=torch.float32)
            b_adv = torch.tensor(np.concatenate(buf_adv), dtype=torch.float32)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
            b_ret = torch.tensor(np.concatenate(buf_ret), dtype=torch.float32)

            for _ in range(5):
                new_logps, entropy, new_vals = model.evaluate(b_obs, b_states, b_acts)
                ratio = torch.exp(new_logps - b_old_logps)
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = nn.MSELoss()(new_vals, b_ret)
                loss = actor_loss + 0.5 * critic_loss - 0.002 * entropy.mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            buf_obs, buf_states, buf_acts, buf_logps, buf_adv, buf_ret = [], [], [], [], [], []

        if ep % 500 == 0:
            print(f"Bolum {ep:4d}/{total_episodes} | Ort. Odul: {np.mean(reward_history[-100:]):6.2f} | "
                  f"Kapsama: %{np.mean(cov_history[-100:]):5.1f} | Carpisma Orani: %{np.mean(col_history[-100:])*100:4.1f}")

    torch.save(model.actor.state_dict(), "./results/swarm_mappo_actor.pt")

    window = 50
    smooth_rew = np.convolve(reward_history, np.ones(window)/window, mode='valid')
    smooth_cov = np.convolve(cov_history, np.ones(window)/window, mode='valid')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(smooth_rew, color="navy", linewidth=2)
    ax1.set_title("MAPPO Egitim Odul Egrisi")
    ax1.set_xlabel("Bolum"); ax1.set_ylabel("Ortalama Odul"); ax1.grid(True, alpha=0.4)

    ax2.plot(smooth_cov, color="darkgreen", linewidth=2)
    ax2.set_title("Suru Alan Kapsama Orani (%)")
    ax2.set_xlabel("Bolum"); ax2.set_ylabel("Kapsama (%)"); ax2.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig("./results/mappo_egitim_grafigi.png", dpi=300)
    print("Egitim tamamlandi ve grafik kaydedildi: ./results/mappo_egitim_grafigi.png")

if __name__ == "__main__":
    train()
