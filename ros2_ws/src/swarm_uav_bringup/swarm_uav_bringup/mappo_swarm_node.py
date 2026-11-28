import os
import numpy as np
import torch
import torch.nn as nn
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

class ActorOnly(nn.Module):
    def __init__(self, obs_dim=28, act_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, act_dim), nn.Tanh()
        )
    def forward(self, x):
        return self.net(x)

class MAPPOSwarmNode(Node):
    def __init__(self):
        super().__init__('mappo_swarm_node')
        self.uav_names = ['uav_0', 'uav_1', 'uav_2']
        self.pubs = {u: self.create_publisher(Twist, f'/{u}/cmd_vel', 10) for u in self.uav_names}

        self.pos = {
            'uav_0': np.array([3.0, 3.0]),
            'uav_1': np.array([3.0, 10.0]),
            'uav_2': np.array([10.0, 3.0])
        }
        self.vel = {u: np.zeros(2) for u in self.uav_names}
        self.obstacles = [(7.0, 7.0, 0.8), (13.0, 8.0, 0.9), (10.0, 14.0, 0.85), (15.0, 15.0, 0.9)]
        self.grid = np.zeros((10, 10), dtype=int)
        self.dt = 0.1

        model_path = os.path.expanduser('~/suru_iha_rl/models/swarm_mappo_actor.pt')
        self.actor = ActorOnly(28, 2)
        self.actor.net.load_state_dict(torch.load(model_path, map_location='cpu'))
        self.actor.eval()
        self.get_logger().info('MAPPO Agirliklari Yuklendi! 3 IHA Dagitik Kontrol Baslatildi.')
        self.timer = self.create_timer(self.dt, self.control_loop)

    def build_obs(self, u):
        p = self.pos[u]
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        rays = np.ones(16, dtype=np.float32)
        for i, ang in enumerate(angles):
            dx, dy = np.cos(ang), np.sin(ang)
            for d in np.linspace(0.2, 5.0, 25):
                px, py = p[0] + dx * d, p[1] + dy * d
                if px <= 0 or px >= 20.0 or py <= 0 or py >= 20.0:
                    rays[i] = d / 5.0; break
                if any((px - ox)**2 + (py - oy)**2 <= r**2 for ox, oy, r in self.obstacles):
                    rays[i] = d / 5.0; break

        unvisited = np.argwhere(self.grid == 0)
        if len(unvisited) > 0:
            centers = (unvisited + 0.5) * 2.0
            diffs = centers - p
            f_dir = diffs[np.argmin(np.linalg.norm(diffs, axis=1))] / 20.0
        else:
            f_dir = np.zeros(2)

        neigh = []
        for other in self.uav_names:
            if other == u: continue
            rp = (self.pos[other] - p) / 20.0
            rv = (self.vel[other] - self.vel[u]) / 2.5
            neigh.extend([rp[0], rp[1], rv[0], rv[1]])

        return np.concatenate([rays, self.vel[u] / 2.5, f_dir, neigh]).astype(np.float32)

    def control_loop(self):
        for u in self.uav_names:
            obs = self.build_obs(u)
            with torch.no_grad():
                act = self.actor(torch.tensor(obs).unsqueeze(0)).squeeze(0).numpy()

            # Guvenlik kalkani
            rep = np.zeros(2)
            for i, rn in enumerate(obs[:16]):
                if rn * 5.0 < 1.4:
                    ang = i * (2 * np.pi / 16)
                    rep -= np.array([np.cos(ang), np.sin(ang)]) * (1.4 - rn * 5.0) * 2.5
            if np.linalg.norm(rep) > 0.05:
                act = np.clip(0.35 * act + rep, -1.0, 1.0)

            self.vel[u] = act * 2.0
            self.pos[u] = np.clip(self.pos[u] + self.vel[u] * self.dt, 0.5, 19.5)
            gx, gy = int(np.clip(self.pos[u][0] / 2.0, 0, 9)), int(np.clip(self.pos[u][1] / 2.0, 0, 9))
            self.grid[gx, gy] = 1

            msg = Twist()
            msg.linear.x = float(self.vel[u][0])
            msg.linear.y = float(self.vel[u][1])
            self.pubs[u].publish(msg)

        cov = np.mean(self.grid) * 100.0
        self.get_logger().info(f'Anlik Suru Alan Kapsama: %{cov:.1f}', throttle_duration_sec=2.0)

def main():
    rclpy.init()
    node = MAPPOSwarmNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
