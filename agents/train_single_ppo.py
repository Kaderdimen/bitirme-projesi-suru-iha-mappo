import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from envs.single_uav_env import SingleUAVEnv

env = SingleUAVEnv(num_obstacles=8)
check_env(env, warn=True)
print("Ortam dogrulamasi basarili!")

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    tensorboard_log="./results/tb_single_ppo/"
)

print("Tek IHA PPO egitimi basliyor...")
model.learn(total_timesteps=150_000)
model.save("./results/single_uav_ppo")
print("Egitim tamamlandi ve model kaydedildi: ./results/single_uav_ppo.zip")
