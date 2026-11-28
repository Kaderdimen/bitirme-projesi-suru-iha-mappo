import functools
import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

class SwarmUAVEnv(ParallelEnv):
    metadata = {"render_modes": ["human"], "name": "swarm_uav_v0"}

    def __init__(self, num_uavs=3, num_obstacles=6, max_steps=350, comm_drop_prob=0.0):
        super().__init__()
        self.num_uavs = num_uavs
        self.possible_agents = [f"uav_{i}" for i in range(num_uavs)]
        self.area_size = 20.0
        self.grid_res = 10  # 10x10 = 100 tarama hücresi (her biri 2x2 m sensör ayak izi)
        self.num_obstacles = num_obstacles
        self.max_steps = max_steps
        self.comm_drop_prob = comm_drop_prob

        self.uav_radius = 0.35
        self.sensor_range = 5.0
        self.num_rays = 16
        self.dt = 0.15
        self.max_speed = 2.5

        # Gözlem: 16 ışın + 2 hız + 2 en yakın taranmamış hücre yönü + (num_uavs - 1) * 4 komşu
        obs_dim = self.num_rays + 4 + (self.num_uavs - 1) * 4
        self._obs_spaces = {
            a: spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
            for a in self.possible_agents
        }
        self._act_spaces = {
            a: spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
            for a in self.possible_agents
        }

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return self._obs_spaces[agent]

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return self._act_spaces[agent]

    def reset(self, seed=None, options=None):
        self.np_random = np.random.default_rng(seed)
        self.agents = self.possible_agents[:]
        self.steps = 0
        self.collisions = 0
        self.coverage_grid = np.zeros((self.grid_res, self.grid_res), dtype=np.int32)

        start_positions = [[3.0, 3.0], [3.0, 10.0], [10.0, 3.0], [10.0, 10.0]]
        self.pos = {a: np.array(start_positions[i], dtype=np.float32) for i, a in enumerate(self.agents)}
        self.vel = {a: np.zeros(2, dtype=np.float32) for a in self.agents}

        self.obstacles = []
        while len(self.obstacles) < self.num_obstacles:
            ox = self.np_random.uniform(4.5, 17.5)
            oy = self.np_random.uniform(4.5, 17.5)
            r = self.np_random.uniform(0.6, 0.95)
            if all(np.linalg.norm([ox - sp[0], oy - sp[1]]) > 2.5 for sp in start_positions[:self.num_uavs]):
                self.obstacles.append((ox, oy, r))

        self._update_coverage()
        return self._get_all_obs(), {a: {} for a in self.agents}

    def _update_coverage(self):
        cell_size = self.area_size / self.grid_res
        for a in self.agents:
            gx = int(np.clip(self.pos[a][0] / cell_size, 0, self.grid_res - 1))
            gy = int(np.clip(self.pos[a][1] / cell_size, 0, self.grid_res - 1))
            self.coverage_grid[gx, gy] = 1

    def _nearest_unvisited_dir(self, agent):
        unvisited = np.argwhere(self.coverage_grid == 0)
        if len(unvisited) == 0:
            return np.zeros(2, dtype=np.float32)
        cell_size = self.area_size / self.grid_res
        centers = (unvisited + 0.5) * cell_size
        diffs = centers - self.pos[agent]
        dists = np.linalg.norm(diffs, axis=1)
        nearest_idx = int(np.argmin(dists))
        return (diffs[nearest_idx] / self.area_size).astype(np.float32)

    def _cast_rays(self, agent):
        p = self.pos[agent]
        angles = np.linspace(0, 2 * np.pi, self.num_rays, endpoint=False)
        readings = np.full(self.num_rays, self.sensor_range, dtype=np.float32)

        for i, ang in enumerate(angles):
            dx, dy = np.cos(ang), np.sin(ang)
            for dist in np.linspace(0.2, self.sensor_range, 25):
                px, py = p[0] + dx * dist, p[1] + dy * dist
                if px <= 0 or px >= self.area_size or py <= 0 or py >= self.area_size:
                    readings[i] = dist
                    break
                hit = False
                for ox, oy, r in self.obstacles:
                    if (px - ox) ** 2 + (py - oy) ** 2 <= r ** 2:
                        readings[i] = dist
                        hit = True
                        break
                if hit:
                    break
        return readings / self.sensor_range

    def _get_all_obs(self):
        obs = {}
        for a in self.agents:
            rays = self._cast_rays(a)
            norm_vel = self.vel[a] / self.max_speed
            frontier_dir = self._nearest_unvisited_dir(a)
            neighbors_info = []
            for other in self.agents:
                if other == a:
                    continue
                if self.np_random.random() < self.comm_drop_prob:
                    neighbors_info.extend([0.0, 0.0, 0.0, 0.0])
                else:
                    rel_p = (self.pos[other] - self.pos[a]) / self.area_size
                    rel_v = (self.vel[other] - self.vel[a]) / self.max_speed
                    neighbors_info.extend([rel_p[0], rel_p[1], rel_v[0], rel_v[1]])
            obs[a] = np.concatenate([rays, norm_vel, frontier_dir, np.array(neighbors_info, dtype=np.float32)]).astype(np.float32)
        return obs

    def step(self, actions):
        self.steps += 1
        rewards = {a: -0.02 for a in self.agents}
        terminations = {a: False for a in self.agents}
        truncations = {a: False for a in self.agents}
        cell_size = self.area_size / self.grid_res

        for a in self.agents:
            act = np.clip(actions[a], -1.0, 1.0)
            self.vel[a] = act * self.max_speed
            self.pos[a] += self.vel[a] * self.dt

        # Yeni hücre tarama ödülü
        for a in self.agents:
            gx = int(np.clip(self.pos[a][0] / cell_size, 0, self.grid_res - 1))
            gy = int(np.clip(self.pos[a][1] / cell_size, 0, self.grid_res - 1))
            if self.coverage_grid[gx, gy] == 0:
                self.coverage_grid[gx, gy] = 1
                rewards[a] += 2.5

        # Duvar ve engel çarpışma/yakınlık cezası
        episode_collision = False
        for a in self.agents:
            p = self.pos[a]
            min_wall_dist = min(p[0], self.area_size - p[0], p[1], self.area_size - p[1])
            if min_wall_dist < 1.2:
                rewards[a] -= (1.2 - min_wall_dist) * 2.0
            if min_wall_dist <= self.uav_radius:
                rewards[a] -= 35.0
                episode_collision = True

            for ox, oy, r in self.obstacles:
                d_obs = np.linalg.norm(p - np.array([ox, oy])) - r
                if d_obs < 1.1:
                    rewards[a] -= (1.1 - d_obs) * 2.0
                if d_obs <= self.uav_radius:
                    rewards[a] -= 35.0
                    episode_collision = True

        # İHA-İHA çarpışma/yakınlık cezası
        for i, a1 in enumerate(self.agents):
            for a2 in self.agents[i + 1:]:
                dist = np.linalg.norm(self.pos[a1] - self.pos[a2])
                if dist < 1.4:
                    rewards[a1] -= (1.4 - dist) * 2.0
                    rewards[a2] -= (1.4 - dist) * 2.0
                if dist <= 2 * self.uav_radius:
                    rewards[a1] -= 35.0
                    rewards[a2] -= 35.0
                    episode_collision = True

        if episode_collision:
            self.collisions += 1
            for a in self.agents:
                terminations[a] = True

        coverage_ratio = float(np.mean(self.coverage_grid))
        if coverage_ratio >= 0.90:
            for a in self.agents:
                rewards[a] += 80.0
                terminations[a] = True

        if self.steps >= self.max_steps:
            for a in self.agents:
                truncations[a] = True

        infos = {a: {"coverage": coverage_ratio, "collisions": self.collisions} for a in self.agents}
        obs = self._get_all_obs()

        if all(terminations.values()) or all(truncations.values()):
            self.agents = []

        return obs, rewards, terminations, truncations, infos
