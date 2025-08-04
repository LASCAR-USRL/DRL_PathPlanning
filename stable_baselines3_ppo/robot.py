import numpy as np

class Robots:

    def __init__(self, robotID) -> None:
        self.collision_wall = 0
        self.collision_robots = 0
        self.n_goal_target = 0
        self.path_lenght_mean = 0.0
        self.rewards = 0.0
        self.reward_mean = 0.0
        self._initial_global_position = np.zeros(2, dtype=np.float32)
        self.agent_global_position = np.zeros(2, dtype=np.float32)
        self.trajectory = []

    def reset(self):
        self._initial_global_position = np.zeros(2, dtype=np.float32)
        self.agent_global_position = np.zeros(2, dtype=np.float32)
        self.trajectory = []

    def set_agent_initial_global_position(self, a_g_p):
        self._initial_global_position = a_g_p

    def set_agent_global_position(self, c_p):
        self.agent_global_position = c_p

    def move(self, direction, n_cells_x, n_cells_y):
        # Atualizar a posição global do agente
        new_position = self.agent_global_position
        new_position[0] = np.clip(new_position[0] + direction[0], 0, n_cells_x - 1)
        new_position[1] = np.clip(new_position[1] + direction[1], 0, n_cells_y - 1)
        self.agent_global_position = new_position
        return self.agent_global_position

    def update_collision(self, _wall_collission, _robots_collision):
        self.collision_wall = _wall_collission
        self.collision_robots = _robots_collision

    def update_goal_target(self, _goal_target):
        self.n_goal_target = _goal_target   

    def update_path_len(self, _path_lenght):
        self.path_lenght_mean = _path_lenght

    def update_rewards(self, _rewards, _reward_mean):
        self.rewards = _rewards
        self.reward_mean = _reward_mean

    def get_information(self):
        return {
            "path_lenght_mean": self.path_lenght_mean,
            "wall_collision": self.collision_wall,
            "robots_collision": self.collision_robots,
            "goals_target": self.n_goal_target,
            "rewards": self.rewards,
            "reward_mean": self.reward_mean
        }

    def update_trajectory(self, _trajectory_length, pos_update_traj):
        pos_update_traj = np.array(pos_update_traj).astype(int).tolist()  # garante lista de inteiros
        self.trajectory.append(pos_update_traj)
        if len(self.trajectory) > _trajectory_length:
            self.trajectory.pop(0)  # remove a mais antiga