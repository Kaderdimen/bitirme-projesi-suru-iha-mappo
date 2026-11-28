import gymnasium as gym
from gymnasium import spaces
import numpy as np

class SingleUAVEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, num_obstacles=8, max_steps=300):
        super().__init__()
        self.area_size = 20.0
        self.num_obstacles = num_obstacles
        self.max_steps = max_steps
        self.uav_radius = 0.35
        self.sensor_range = 5.0
        self.num_rays = 16
        self.dt = 0.1
        self.max_speed = 2.0

        # Eylem: [vx, vy] hız komutları (-1 ile 1 arası normalize)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Gözlem: 16 ışın mesafesi + kendi hızı (2) + hedefe göreli konum (2) = 20 boyut
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(20,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.pos = np.array([2.0, 2.0], dtype=np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        self.goal = np.array([18.0, 18.0], dtype=np.float32)

        # Rastgele statik engeller (x, y, yarıçap)
        self.obstacles = []
        while len(self.obstacles) < self.num_obstacles:
            ox = self.np_random.uniform(4.0, 16.0)
            oy = self.np_random.uniform(4.0, 16.0)
            r = self.np_random.uniform(0.6, 1.2)
            if np.linalg.norm([ox - 2.0, oy - 2.0]) > 2.5 and np.linalg.norm([ox - 18.0, oy - 18.0]) > 2.5:
                self.obstacles.append((ox, oy, r))

        self.prev_dist = np.linalg.norm(self.goal - self.pos)
        return self._get_obs(), {}

    def _cast_rays(self):
        angles = np.linspace(0, 2 * np.pi, self.num_rays, endpoint=False)
        readings = np.full(self.num_rays, self.sensor_range, dtype=np.float32)

        for i, ang in enumerate(angles):
            dx, dy = np.cos(ang), np.sin(ang)
            # Duvar mesafesi
            for dist in np.linspace(0.1, self.sensor_range, 50):
                px, py = self.pos[0] + dx * dist, self.pos[1] + dy * dist
                if px <= 0 or px >= self.area_size or py <= 0 or py >= self.area_size:
                    readings[i] = dist
                    break
                # Engel mesafesi
                hit = False
                for ox, oy, r in self.obstacles:
                    if (px - ox) ** 2 + (py - oy) ** 2 <= r ** 2:
                        readings[i] = dist
                        hit = True
                        break
                if hit:
                    break
        return readings / self.sensor_range

    def _get_obs(self):
        rays = self._cast_rays()
        rel_goal = (self.goal - self.pos) / self.area_size
        norm_vel = self.vel / self.max_speed
        return np.concatenate([rays, norm_vel, rel_goal]).astype(np.float32)

    def step(self, action):
        self.steps += 1
        self.vel = np.clip(action, -1.0, 1.0) * self.max_speed
        self.pos += self.vel * self.dt

        dist_to_goal = np.linalg.norm(self.goal - self.pos)
        reward = (self.prev_dist - dist_to_goal) * 2.0 - 0.05  # Hedefe yaklaşma ödülü - zaman cezası
        self.prev_dist = dist_to_goal

        terminated = False
        truncated = False
        info = {"is_success": False}

        # Duvar çarpışma kontrolü
        if (self.pos[0] <= self.uav_radius or self.pos[0] >= self.area_size - self.uav_radius or
                self.pos[1] <= self.uav_radius or self.pos[1] >= self.area_size - self.uav_radius):
            reward = -50.0
            terminated = True

        # Engel çarpışma kontrolü
        for ox, oy, r in self.obstacles:
            if np.linalg.norm(self.pos - np.array([ox, oy])) <= (r + self.uav_radius):
                reward = -50.0
                terminated = True
                break

        # Hedefe ulaşma kontrolü
        if not terminated and dist_to_goal <= 0.8:
            reward = 100.0
            terminated = True
            info["is_success"] = True

        if self.steps >= self.max_steps:
            truncated = True

        return self._get_obs(), float(reward), terminated, truncated, info
