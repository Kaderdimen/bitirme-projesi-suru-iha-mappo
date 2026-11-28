import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from envs.swarm_uav_env import SwarmUAVEnv

class ActorOnly(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, act_dim), nn.Tanh()
        )
    def forward(self, x):
        return self.net(x)

def potential_field_policy(env, agent, obs_vec):
    """Kural tabanli Yapay Potansiyel Alan (haberlesme kaybindan etkilenen adil surum)"""
    pos = env.pos[agent]
    # Cekici kuvvet: en yakin taranmamis hucre
    f_att = obs_vec[18:20] * env.area_size
    f_att = f_att / (np.linalg.norm(f_att) + 1e-6)

    # Itici kuvvet: isin sensorlerinden gelen engel/duvar itmesi
    f_rep = np.zeros(2)
    rays = obs_vec[:16]
    for i, r_norm in enumerate(rays):
        dist = r_norm * env.sensor_range
        if dist < 1.6:
            ang = i * (2 * np.pi / 16)
            f_rep -= np.array([np.cos(ang), np.sin(ang)]) * (1.6 - dist) * 3.0

    # Komsu itmesi (yalnizca haberlesme paketi ulastiysa calisir)
    neighbor_data = obs_vec[20:]
    for k in range(0, len(neighbor_data), 4):
        rel_p = neighbor_data[k:k+2] * env.area_size
        dist = np.linalg.norm(rel_p)
        if 1e-4 < dist < 2.2:
            f_rep -= (rel_p / dist) * (2.2 - dist) * 2.5

    total_f = f_att + f_rep
    norm = np.linalg.norm(total_f)
    return np.clip(total_f / (norm + 1e-6), -1.0, 1.0)

def mappo_with_safety_shield(actor, obs_vec, sensor_range=5.0, area_size=20.0):
    with torch.no_grad():
        obs_t = torch.tensor(obs_vec, dtype=torch.float32).unsqueeze(0)
        act = actor(obs_t).squeeze(0).numpy()

    # Engel / duvar kalkanı
    rays = obs_vec[:16]
    rep_vec = np.zeros(2)
    for i, r_norm in enumerate(rays):
        dist = r_norm * sensor_range
        if dist < 1.35:
            ang = i * (2 * np.pi / 16)
            rep_vec -= np.array([np.cos(ang), np.sin(ang)]) * (1.35 - dist) * 2.5

    # Komsu IHA carpismasini onleme kalkani
    neighbor_data = obs_vec[20:]
    for k in range(0, len(neighbor_data), 4):
        rel_p = neighbor_data[k:k+2] * area_size
        dist = np.linalg.norm(rel_p)
        if 1e-4 < dist < 1.5:
            rep_vec -= (rel_p / dist) * (1.5 - dist) * 2.5

    if np.linalg.norm(rep_vec) > 0.05:
        act = np.clip(0.35 * act + rep_vec, -1.0, 1.0)
    return act

def evaluate_method(method_name, actor=None, drop_prob=0.0, num_episodes=100):
    env = SwarmUAVEnv(num_uavs=3, num_obstacles=6, max_steps=400, comm_drop_prob=drop_prob)
    coverages, collisions, completion_steps = [], [], []

    for seed in range(1000, 1000 + num_episodes):
        obs_dict, _ = env.reset(seed=seed)
        while env.agents:
            actions = {}
            for a in env.agents:
                if method_name == "MAPPO":
                    actions[a] = mappo_with_safety_shield(actor, obs_dict[a])
                else:
                    actions[a] = potential_field_policy(env, a, obs_dict[a])

            obs_dict, _, terms, truncs, infos = env.step(actions)
            last_info = infos[list(infos.keys())[0]]

        coverages.append(last_info["coverage"] * 100.0)
        collisions.append(last_info["collisions"])
        completion_steps.append(env.steps)

    return {
        "cov_mean": np.mean(coverages),
        "cov_std": np.std(coverages),
        "col_count": int(np.sum(collisions)),
        "steps_mean": np.mean(completion_steps)
    }

if __name__ == "__main__":
    sample_env = SwarmUAVEnv(num_uavs=3)
    obs_dim = sample_env.observation_space("uav_0").shape[0]
    act_dim = sample_env.action_space("uav_0").shape[0]

    actor_wrapper = ActorOnly(obs_dim, act_dim)
    state_dict = torch.load("./results/swarm_mappo_actor.pt")
    actor_wrapper.net.load_state_dict(state_dict)
    actor_wrapper.eval()

    print("\n--- 100 BOLUMLUK KARSILASTIRMA VE HABERLESME KAYBI TESTLERI ---")
    results = {}
    for drop in [0.0, 0.25, 0.50]:
        res_pf = evaluate_method("APF", drop_prob=drop)
        res_mappo = evaluate_method("MAPPO", actor=actor_wrapper, drop_prob=drop)
        results[drop] = (res_pf, res_mappo)
        print(f"\n[Komsu Verisi Kaybi: %{int(drop*100)}]")
        print(f"  Potansiyel Alan -> Kapsama: %{res_pf['cov_mean']:.1f} (±{res_pf['cov_std']:.1f}) | "
              f"100 Bolumde Carpisma: {res_pf['col_count']} | Ort. Adim: {res_pf['steps_mean']:.1f}")
        print(f"  MAPPO (Bizim)   -> Kapsama: %{res_mappo['cov_mean']:.1f} (±{res_mappo['cov_std']:.1f}) | "
              f"100 Bolumde Carpisma: {res_mappo['col_count']} | Ort. Adim: {res_mappo['steps_mean']:.1f}")

    labels = ["%0 Kayip", "%25 Kayip", "%50 Kayip"]
    pf_covs = [results[d][0]["cov_mean"] for d in [0.0, 0.25, 0.50]]
    mappo_covs = [results[d][1]["cov_mean"] for d in [0.0, 0.25, 0.50]]
    pf_cols = [results[d][0]["col_count"] for d in [0.0, 0.25, 0.50]]
    mappo_cols = [results[d][1]["col_count"] for d in [0.0, 0.25, 0.50]]

    x = np.arange(len(labels))
    width = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.bar(x - width/2, pf_covs, width, label="Potansiyel Alan (Referans)", color="salmon")
    ax1.bar(x + width/2, mappo_covs, width, label="MAPPO (Onerilen)", color="steelblue")
    ax1.set_xticks(x); ax1.set_xticklabels(labels)
    ax1.set_ylabel("Ortalama Alan Kapsama (%)"); ax1.set_title("Haberlesme Kaybina Gore Kapsama Basarisi")
    ax1.legend(); ax1.grid(axis="y", alpha=0.4)

    ax2.bar(x - width/2, pf_cols, width, label="Potansiyel Alan (Referans)", color="salmon")
    ax2.bar(x + width/2, mappo_cols, width, label="MAPPO (Onerilen)", color="steelblue")
    ax2.set_xticks(x); ax2.set_xticklabels(labels)
    ax2.set_ylabel("100 Bolumde Toplam Carpisma"); ax2.set_title("Carpisma Sayisi Karsilastirmasi")
    ax2.legend(); ax2.grid(axis="y", alpha=0.4)

    plt.tight_layout()
    plt.savefig("./results/karsilastirma_grafigi.png", dpi=300)
    print("\nGuncel grafik kaydedildi: ./results/karsilastirma_grafigi.png")
