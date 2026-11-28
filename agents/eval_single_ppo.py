import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from envs.single_uav_env import SingleUAVEnv

env = SingleUAVEnv(num_obstacles=8)
model = PPO.load("./results/single_uav_ppo")

successes, collisions, timeouts = 0, 0, 0
for seed in range(100):
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    if info["is_success"]:
        successes += 1
    elif terminated:
        collisions += 1
    else:
        timeouts += 1

print(f"100 Test Sonucu -> Basari: %{successes}, Carpisma: %{collisions}, Zaman Asimi: %{timeouts}")

# Rapor icin 3 ornek senaryo cizimi
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for idx, seed in enumerate([10, 25, 42]):
    obs, _ = env.reset(seed=seed)
    traj = [env.pos.copy()]
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        traj.append(env.pos.copy())
        done = terminated or truncated
    traj = np.array(traj)
    ax = axes[idx]
    ax.set_xlim(0, 20); ax.set_ylim(0, 20); ax.set_aspect("equal")
    for ox, oy, r in env.obstacles:
        ax.add_patch(plt.Circle((ox, oy), r, color="crimson", alpha=0.6))
    ax.plot(traj[:, 0], traj[:, 1], "b-", linewidth=2, label="PPO Yorungesi")
    ax.plot(2, 2, "go", markersize=8, label="Baslangic")
    ax.plot(18, 18, "k*", markersize=12, label="Hedef")
    ax.set_title(f"Senaryo {idx+1} (Seed {seed})")
    ax.grid(True, linestyle="--", alpha=0.4)
    if idx == 0:
        ax.legend(loc="upper left", fontsize=8)

plt.tight_layout()
plt.savefig("./results/tek_iha_test_yorunge.png", dpi=300)
print("Gorsel kaydedildi: ./results/tek_iha_test_yorunge.png")
