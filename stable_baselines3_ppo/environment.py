import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import gc
from robot import Robots
import json
from collections import Counter

class SingleAgentEnv(gym.Env):

    with open("parameters.json", "r") as parameters_file:
        parameters = json.load(parameters_file)

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": parameters["visualization"]["FPS"],
    }

    def __init__(self, n_steps=None, dqn=False, ddpg=False, inference=False):
        super(SingleAgentEnv, self).__init__()

        #robot parameters
        self.num_robots = self.parameters["agent"]["num_robots"]
        self.start_safe_dist = self.parameters["agent"]["start_safe_dist"]
        self.robots = []
        self.laser_map_size = self.parameters["agent"]["laser_map_size"]
        self.laser_map = None
        self.trajectory_length = self.parameters["agent"]["trajectory_length"]
        self.all_rewards_episode = []
        self.num_random_robots = self.parameters["agent"]["num_random_robots"]
        self.robot_cells = 0.7
        self.safe_distance = self.parameters["agent"]["safe_distance"]
        self.random_robots_positions = [np.zeros(2, dtype=np.int32) for _ in range(self.num_random_robots)]
        self.visible_random_robots = []
        self.collision_fix = {}
        self.collision_mov = {}
        for i in range(self.num_robots):
            self.collision_fix [i] = 0
            self.collision_mov [i] = 0
        self.n_goal_target = 0
        self.target_cell = 0.5
        self.path_len = 0
        self.total_step = 0

        # render parameters
        self.visualization = self.parameters["visualization"]["visualization"]
        self.draw_agent = self.parameters["visualization"]["draw_agent"]
        self.draw_target = self.parameters["visualization"]["draw_target"]
        self.draw_trajectory = self.parameters["visualization"]["draw_trajectory"]
        self.visualization_text = self.parameters["visualization"]["text"]
        self.grid_lines = self.parameters["visualization"]["grid_lines"]
        self.inference = inference

        # Map variables
        self.map_file_path = self.parameters["map"]["map_file_path"]
        self.pix_square_size = self.parameters["map"]["pix_square_size"] #é o tamanho de cada célula na grid, definido em pixels.
        self.flip_map_horizontally = self.parameters["map"]["flip_map_horizontally"] #Se "true" inverter o mapa horizontalmente.
        self.flip_map_vertically = self.parameters["map"]["flip_map_vertically"] #Se "true" inverter o mapa horizontalmente.
        self.canvas = pygame.image.load(self.map_file_path)
        self.clean_canvas = pygame.image.load(self.map_file_path)
        self.window_width = self.canvas.get_width() #são as dimensões do mapa em pixels.
        self.window_height = self.canvas.get_height() #são as dimensões do mapa em pixels.
        self.n_cells_x = int(self.window_width / self.pix_square_size) #Representa o número de células ao longo da largura do mapa.
        self.n_cells_y = int(self.window_height / self.pix_square_size) #Representa o número de células ao longo da altura do mapa.
        self.occupied_cells = 1.0

        # Trainning parameters
        if n_steps is None:
            n_steps = self.parameters["train"]["n_steps"]
        self.n_steps = n_steps
        self.current_step = 0
        self.next_print = self.n_steps
        self.all_paths_episode = []
        self.first_distance = 0.0
        if self.n_cells_x > self.n_cells_y: self.closest_distance = self.n_cells_x
        else: self.closest_distance = self.n_cells_y
        self.dqn = dqn
        self.ddpg = ddpg

        # Rewards
        self.collision_penalty = self.parameters["reward"]["collision"]
        self.walking = self.parameters["reward"]["walking"]
        self.goal_target_rw = self.parameters["reward"]["goal_target"]
        self.towards_goal = self.parameters["reward"]["towards_goal"]
        self.repeated_pose = self.parameters["reward"]["repeated_pose"]
        self.distance_mobile = self.parameters["reward"]["distance_mobile"]
        self.collision_mobile = self.parameters["reward"]["collision_mobile"]
        self.reward = 0.0

        # Action space
        if self.dqn:
            self.action_space = spaces.Discrete(8)
        elif self.ddpg:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        else:
            self.action_space = spaces.MultiDiscrete([8] * self.num_robots)

        self._action_to_direction = {
            0: np.array([-1, -1]),
            1: np.array([-1, 0]),
            2: np.array([-1, 1]),
            3: np.array([0, -1]),
            4: np.array([0, 1]),
            5: np.array([1, -1]),
            6: np.array([1, 0]),
            7: np.array([1, 1]),            
        }
           
        # Observation space
        self.obs_laser_map = self.parameters["observation"]["laser_map"]
        self.obs_relative_position_target = self.parameters["observation"]["relative_position_target"]
        self.distance_goal_target = self.parameters["observation"]["distance_goal_target"]        
        self.observation_space = spaces.Dict({})
        if self.obs_laser_map:
            self.observation_space.spaces.update({
                f"laser_map_robot{i}": spaces.Box(low=0.0, high=1.0, shape=(self.laser_map_size*self.laser_map_size,), dtype=np.float32)
                for i in range(self.num_robots)
            })
        if self.obs_relative_position_target:
            if self.n_cells_x > self.n_cells_y: highest = self.n_cells_x
            else: highest = self.n_cells_y    
            self.observation_space.spaces.update({
                f"relative_position_target{i}": spaces.Box(low=-highest, high=highest, shape=(2,), dtype=np.float32)
                for i in range(self.num_robots)
            })

        # Render
        if self.visualization:
            render_mode="human"
        else:
            render_mode=None
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.window = None
        self.clock = None
        self._init_map()

        # Here will create each robot
        for i in range(self.num_robots):
            self.robots.append(Robots(i))

    def _init_map(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            pygame.display.set_caption(f"Exploration with {self.num_robots} robots on the {self.map_file_path}")
            self.window_width = self.canvas.get_width()
            self.window_height = self.canvas.get_height()                   
            self.window = pygame.display.set_mode((self.window_width, self.window_height))
        else:
            self.window_width = self.canvas.get_width()
            self.window_height = self.canvas.get_height()  

        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        if self.render_mode == "human":
            self.font = pygame.font.SysFont('didot.ttc', 25)  # Fonte padrão com tamanho 36

        # Determine obstacle in the grid matrix
        self.grid_matrix = np.zeros((self.n_cells_x, self.n_cells_y), dtype=np.float32)

        for x in range(self.n_cells_x):
            for y in range(self.n_cells_y):
                found_obstacle = False
                for i in range(int(self.pix_square_size)):
                    if found_obstacle:
                        break
                    for j in range(int(self.pix_square_size)):
                        pixel = pygame.Surface.get_at(
                            self.canvas,
                            (int(i + x * self.pix_square_size), int(j + y * self.pix_square_size)),
                        )
                        if (pixel[0] != 255) or (pixel[1] != 255) or (pixel[2] != 255):
                            # Check whether to flip horizontally
                            x_pos = self.n_cells_x - 1 - x if self.flip_map_horizontally else x
                            # Check whether to flip vertically
                            y_pos = self.n_cells_y - 1 - y if self.flip_map_vertically else y
                            # Fill the grid in the correct position
                            self.grid_matrix[x_pos][y_pos] = self.occupied_cells
                            found_obstacle = True
                            break   

    def get_laser_map(self, robot_id):
        # Obter posição global do robô
        robot_pos = self.robots[robot_id].agent_global_position.astype(np.int32)
        half = self.laser_map_size // 2

        # Coordenadas iniciais e finais do corte
        x_start = robot_pos[0] - half
        y_start = robot_pos[1] - half
        x_end = x_start + self.laser_map_size
        y_end = y_start + self.laser_map_size

        # Inicializar mapa local preenchido com obstáculos
        self.laser_map = np.full((self.laser_map_size, self.laser_map_size), self.occupied_cells, dtype=np.float32)

        # Calcular os limites da área que vai copiar da grid_matrix (mapa global)
        src_x_start = max(0, x_start)
        src_y_start = max(0, y_start)
        src_x_end = min(self.n_cells_x, x_end)
        src_y_end = min(self.n_cells_y, y_end)

        #Determina a posição correspondente no laser_map onde a parte válida do grid_matrix será copiada.
        dst_x_start = src_x_start - x_start
        dst_y_start = src_y_start - y_start
        dst_x_end = dst_x_start + (src_x_end - src_x_start)
        dst_y_end = dst_y_start + (src_y_end - src_y_start)

        # Copiar os dados do grid para o laser_map
        self.laser_map[dst_x_start:dst_x_end, dst_y_start:dst_y_end] = self.grid_matrix[src_x_start:src_x_end, src_y_start:src_y_end]

        # Adiciona obstáculos móveis (robôs aleatórios) ao laser_map
        for obs_pos in self.random_robots_positions:
            ox, oy = obs_pos.astype(int)
            if x_start <= ox < x_end and y_start <= oy < y_end:
                lx = ox - x_start  # posição relativa no laser_map
                ly = oy - y_start
                self.laser_map[lx, ly] = self.robot_cells

        # Inserir a target no laser_map
        tx, ty = self.target_position.astype(int)
        if x_start <= tx < x_end and y_start <= ty < y_end:
            lx = tx - x_start  # posição relativa no laser_map
            ly = ty - y_start
            self.laser_map[lx, ly] = self.target_cell  # valor intermediário (diferente de obstáculo)

        return self.laser_map.flatten()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random, seed = gym.utils.seeding.np_random(seed)

        # Render reset
        if self.render_mode == "human":
            self.canvas = self.clean_canvas.copy()

        # Rewards reset
        self.reward = 0.0
        if self.n_cells_x > self.n_cells_y: self.closest_distance = self.n_cells_x
        else: self.closest_distance = self.n_cells_y   
        self.first_distance = 0.0
        
        for robo in self.robots:
            robo.trajectory = []  # limpa trajetória
     
        # Target initial position uniformly at random
        repeating = True
        self.target_position = np.zeros(2, dtype=np.int32)
        while repeating:
            repeating = False
            # Gera posição aleatória segura (fora da borda)
            x = np.random.randint(self.start_safe_dist, self.n_cells_x - self.start_safe_dist)
            y = np.random.randint(self.start_safe_dist, self.n_cells_y - self.start_safe_dist)
            self.target_position = np.array([x, y], dtype=np.int32)
            # Verifica se a posição sorteada está em uma célula ocupada
            if self.grid_matrix[x, y] == self.occupied_cells:
                repeating = True

        # Agent's initial position uniformly at random
        taken_positions = []
        for i in range(self.num_robots):
            # Resetar variáveis do robô
            self.robots[i].reset()
            repeating = True
            curr_position = np.zeros(2, dtype=np.int32)

            while repeating:
                repeating = False
                # Gera uma posição aleatória segura (evita bordas)
                x = np.random.randint(self.start_safe_dist, self.n_cells_x - self.start_safe_dist)
                y = np.random.randint(self.start_safe_dist, self.n_cells_y - self.start_safe_dist)
                curr_position = np.array([x, y], dtype=np.int32)
                # Verifica se a célula está ocupada
                if self.grid_matrix[x, y] == self.occupied_cells:
                    repeating = True
                # Verifica se essa posição já foi escolhida por outro robô
                for pos in taken_positions:
                    if np.array_equal(curr_position, pos):
                        repeating = True
                        break
            taken_positions.append(curr_position)

        for i in range(self.num_robots):
            self.robots[i].set_agent_initial_global_position(taken_positions[i])
            self.robots[i].set_agent_global_position(taken_positions[i])

        self.last_distance = {}
        for i in range(self.num_robots):
            dist = np.linalg.norm(self.robots[i].agent_global_position - self.target_position)
            self.last_distance[i] = dist

        self.random_robots_positions = []
        for i in range(self.num_random_robots):
            repeating = True
            while repeating:
                repeating = False
                # Gera uma posição aleatória segura (evita bordas)
                x = np.random.randint(self.start_safe_dist, self.n_cells_x - self.start_safe_dist)
                y = np.random.randint(self.start_safe_dist, self.n_cells_y - self.start_safe_dist)
                curr_position = np.array([x, y], dtype=np.int32)
                # Verifica se a célula está ocupada
                if self.grid_matrix[x, y] == self.occupied_cells:
                    repeating = True
                    continue
                # Verificar se essa posição já foi escolhida por outro robot
                if any(np.array_equal(curr_position, pos) for pos in taken_positions):
                    repeating = True
                    continue
                # Verifica se essa posição é a posição da target
                if np.array_equal(curr_position, self.target_position):
                    repeating = True
            self.random_robots_positions.append(curr_position)

        if self.render_mode == "human":
            self._render_frame()

        return self.get_observations(), self.get_info()

    def step(self, action):
        if self.ddpg:
            # Mapear [-1,1] -> [0,7]
            action_scaled = 0.5 * (action[0] + 1.0) * 7.0
            action = int(np.clip(np.round(action_scaled), 0, 7))

        self.current_step += 1 #passos desde o início do episódio até o final do episódio
        self.path_len += 1     #passos desde o início do episódio até uma colisão ou atingir target        
        self.total_step += 1   #passos desde o início do treino

        add_pos = [] # Pegar todos os "actions" e são colocados em "add_pos"
        actions = np.array(action).flatten().astype(int).tolist()     
        for i in range(self.num_robots):
            # Update curr_pos e append curr_pos em add_pos do robô i          
            action_item = actions[i]
            direction = self._action_to_direction[action_item]
            curr_pos = self.robots[i].move(direction, self.n_cells_x, self.n_cells_y)
            add_pos.append(curr_pos)
            self.robots[i].update_trajectory(self.trajectory_length, add_pos[i])

        # Mover robôs aleatórios (obstáculos móveis)
        for i in range(self.num_random_robots):
            dx, dy = np.random.choice([-1, 0, 1]), np.random.choice([-1, 0, 1])
            new_x = np.clip(self.random_robots_positions[i][0] + dx, 0, self.n_cells_x - 1)
            new_y = np.clip(self.random_robots_positions[i][1] + dy, 0, self.n_cells_y - 1)
            if self.grid_matrix[new_x, new_y] != self.occupied_cells:
                self.random_robots_positions[i] = np.array([new_x, new_y], dtype=np.int32)

        # Para cada robô de treino, calcular obstáculos visíveis
        self.visible_random_robots = {}
        for i in range(self.num_robots):
            robot_pos = self.robots[i].agent_global_position.astype(int)
            half = self.laser_map_size // 2
            x_start = robot_pos[0] - half
            y_start = robot_pos[1] - half
            x_end = x_start + self.laser_map_size
            y_end = y_start + self.laser_map_size

            visibles = []
            for obs_pos in self.random_robots_positions:
                ox, oy = obs_pos.astype(int)
                if x_start <= ox < x_end and y_start <= oy < y_end:
                    visibles.append(obs_pos.copy())
            self.visible_random_robots[i] = visibles  # visíveis para o robô i

        # Critérios de terminação
        terminated = False  # colisão com obstáculo ou colisão com robô ou alcançou o alvo 
        truncated = False # atingiu o final do episódio

        # TERMINATED: Verifica colisões com obstáulos fixos        
        for i in range(self.num_robots):
            _x, _y = map(int, add_pos[i])  # nova posição do robô i
            # Verifica colisão diretamente no grid
            if self.grid_matrix[_x][_y] == self.occupied_cells:
                if len(self.robots[i].trajectory) >= 1:
                    self.robots[i].trajectory.pop()  # remove o ponto dentro do obstáculo (não pinta a trajetória)
                if len(self.robots[i].trajectory) >= 1:
                    self.robots[i].set_agent_global_position(np.array(self.robots[i].trajectory[-1], dtype=np.float32))  # voltar para não pintar
                self.reward += self.collision_penalty
                self.collision_fix[i] += 1
                self.robots[i].update_collision(self.collision_fix[i], self.collision_mov[i])
                self.all_paths_episode.append(self.path_len)
                self.all_rewards_episode.append(self.reward)
                self.path_len = 0
                terminated = True
                break
            # Verifica colisão em diagonal no grid (colisão por canto (corner cutting))
            traj = self.robots[i].trajectory
            if len(traj) >= 2:
                prev_x, prev_y = traj[-2][0], traj[-2][1]  # posição anterior do robô
                dx = _x - prev_x
                dy = _y - prev_y
                if dx != 0 and dy != 0:
                    if (self.grid_matrix[prev_x + dx][prev_y] == self.occupied_cells or
                        self.grid_matrix[prev_x][prev_y + dy] == self.occupied_cells):
                        self.reward += self.collision_penalty
                        self.collision_fix[i] += 1
                        self.robots[i].update_collision(self.collision_fix[i], self.collision_mov[i])
                        self.all_paths_episode.append(self.path_len)
                        self.all_rewards_episode.append(self.reward)
                        self.path_len = 0
                        terminated = True
                        break

        # TERMINATED: Verificar colisões entre robôs (após todos se moverem add_pos)
        if self.num_robots > 1:
            positions_list = [tuple(pos.tolist()) for pos in add_pos]  # tuplas para serem contáveis
            pos_counts = Counter(positions_list)
            for i, pos in enumerate(positions_list):
                if pos_counts[pos] > 1:            
                    self.reward += self.collision_penalty
                    self.collision_mov[i] += 1
                    self.robots[i].update_collision(self.collision_fix[i], self.collision_mov[i])
                    self.all_paths_episode.append(self.path_len)
                    self.all_rewards_episode.append(self.reward)
                    self.path_len = 0
                    terminated = True

        # TERMINATED: Verifica colisão com robôs aleatórios (obstáculos móveis)
        for i in range(self.num_robots):
            _x, _y = map(int, add_pos[i])  # nova posição do robô i
            for obs_pos in self.random_robots_positions:
                if np.array_equal(obs_pos, [int(_x), int(_y)]):
                    self.reward += self.collision_mobile                    
                    self.collision_mov[i] += 1
                    self.robots[i].update_collision(self.collision_fix[i], self.collision_mov[i])
                    self.all_paths_episode.append(self.path_len)
                    self.all_rewards_episode.append(self.reward)
                    self.path_len = 0
                    terminated = True
                    break

        # TERMINATED: Verificar se atingiu a target
        for i in range(self.num_robots):
            relative_position = self.target_position - self.robots[i].agent_global_position 
            abs_position = np.abs(relative_position)
            if abs_position[0] < self.distance_goal_target and abs_position[1] < self.distance_goal_target:
                self.reward += self.goal_target_rw
                self.n_goal_target += 1
                self.robots[i].update_goal_target(self.n_goal_target)
                self.all_paths_episode.append(self.path_len)
                self.all_rewards_episode.append(self.reward)
                self.path_len = 0
                terminated = True
            distance = np.linalg.norm(abs_position.astype(np.float32))    
            if self.first_distance == 0.0:
                self.first_distance = distance
            #if self.closest_distance > distance:
            #    self.closest_distance = distance
            #    self.reward += (self.first_distance - self.closest_distance) * self.towards_goal
            reward_towards = self.last_distance[i] - distance
            self.reward += reward_towards * self.towards_goal
            self.last_distance[i] = distance

        # TRUNCATED: Verificar se atingiu o número de passos do episódio
        if self.current_step >= self.n_steps:
            truncated = True
            for i in range(self.num_robots):
                self.robots[i].update_collision(self.collision_fix[i], self.collision_mov[i])
                if self.n_goal_target == 0:
                    self.robots[i].update_goal_target(0)
            self.all_paths_episode.append(self.path_len)
            self.all_rewards_episode.append(self.reward)
            self.path_len = 0

        if not terminated and not truncated:
            # While walking without colliding or reaching the target
            self.reward += self.walking
            self.all_rewards_episode.append(self.reward)            

            # Aplica penalidade com base em quantas vezes posições se repetem.
            for i in range(self.num_robots):
                pos_counts = {}
                for pos in self.robots[i].trajectory[-10:]:
                    key = tuple(pos)
                    pos_counts[key] = pos_counts.get(key, 0) + 1

                repeated = sum(1 for count in pos_counts.values() if count > 1)
                self.reward += repeated * self.repeated_pose

            # Aplicar penalidade para proximidade com os obstáculos móveis (robôs aleatórios)
            for i in range(self.num_robots):
                robot_pos = self.robots[i].agent_global_position.astype(np.float32)
                last_pos = np.array(self.robots[i].trajectory[-2], dtype=np.float32) if len(self.robots[i].trajectory) >= 2 else robot_pos
                move_dir = robot_pos - last_pos
                if np.linalg.norm(move_dir) > 0:
                    move_dir = move_dir / np.linalg.norm(move_dir)

                for obs_pos in self.visible_random_robots.get(i, []):
                    direction = obs_pos.astype(np.float32) - robot_pos
                    dist = np.linalg.norm(direction)

                    if dist <= self.safe_distance:
                        unit_dir = direction / dist if dist > 0 else np.zeros(2)
                        cos_angle = np.dot(move_dir, unit_dir)
                        # Penaliza mais se estiver indo na direção do obstáculo
                        self.reward -= self.distance_mobile * (1 + cos_angle)  # se cos_angle=1 → punição 2x; se cos=-1 → punição 0x
                        # Fator de proximidade: penaliza mais quanto mais próximo estiver
                    #3)    proximity_factor = self.safe_distance + 1 - dist
                    #3)    self.reward -= self.distance_mobile * (1 + cos_angle) * proximity_factor
                    #3)if dist > self.safe_distance + 1:
                    #)    self.reward += abs(self.distance_mobile) * 0.8
                    else:
                        self.reward += self.distance_mobile * 0.5
                    #2)else:
                    #2)    self.reward += self.distance_mobile * 0.5  # recompensa se está longe
                    #1)    self.reward -= self.distance_mobile * 5
                    #1)else:
                    #1)    self.reward += self.distance_mobile
        if self.all_rewards_episode:
            if isinstance(self.all_rewards_episode, list):
                rewards_array = np.array(self.all_rewards_episode, dtype=np.float32)
            else:
                rewards_array = self.all_rewards_episode

            mean_reward = float(np.mean(rewards_array))
        else:
            mean_reward = 0.0

        self.robots[0].update_rewards(self.reward, mean_reward)

        # Quando atingir "train:n_steps":
        if self.total_step >= self.next_print: 
            self.next_print = self.total_step + self.n_steps
            self.current_step = 0
            self.n_goal_target = 0
            # Calcular média do path length
            if isinstance(self.all_paths_episode, list):
                values = np.array(self.all_paths_episode, dtype=np.float32)
            else:
                values = self.all_paths_episode
            mean_path_len = float(np.mean(values))
            self.robots[0].update_path_len(mean_path_len)
            self.all_paths_episode = []
            self.all_rewards_episode = []
            for i in range(self.num_robots):
                self.collision_fix[i] = 0
                self.collision_mov[i] = 0

        # Renderizar, se necessário
        if self.render_mode == "human":
            self._render_frame()
        
        # limpa trajetória
        if terminated or truncated:
            for robo in self.robots:
                robo.trajectory = []  

        # Forçar limpeza de memória a cada 10 mil passos
        # Isso pode evitar: Lentidão crescente, Queda de performance com o tempo
        if self.total_step % 10000 == 0:
            gc.collect()    

        return self.get_observations(), float(self.reward), terminated, truncated, self.get_info()

    def get_info(self):
        info = {}
        for i in range(self.num_robots):
            info_robot = self.robots[i].get_information()  # owner is robot
            info[i] = info_robot 
        return info
    
    def get_observations(self):
        observations = {}
        for i in range(self.num_robots):
            if self.obs_laser_map:
                observations[f"laser_map_robot{i}"] = self.get_laser_map(i)
            if self.obs_relative_position_target:
                relative_position = self.target_position - self.robots[i].agent_global_position
                observations[f"relative_position_target{i}"] = relative_position.astype(np.float32)
        return observations

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def render_text(self, text, position):
        text_surface = self.font.render(text, True, (0, 0, 0)) # Renderizar o texto com cor branca (RGB)        
        self.canvas.blit(text_surface, position) # Desenhar o texto na posição desejada

    def _render_frame(self):
        self.canvas = self.clean_canvas.copy()
        if self.window is not None and self.render_mode == "human":
            pix_square_size_tuple = (self.pix_square_size + 1, self.pix_square_size + 1)

            # Draw obstacles (black) 
            for x in range(self.n_cells_x):
                for y in range(self.n_cells_y):
                    xy_square_size_tuple =  (self.pix_square_size * x, self.pix_square_size * y)        
                    if self.grid_matrix[x, y] == self.occupied_cells:
                        pygame.draw.rect(
                            self.canvas,
                            (0,0,0),
                            pygame.Rect(
                                xy_square_size_tuple,
                                pix_square_size_tuple,
                            ),
                        )
            
            # Pinta cada robô em TREINAMENTO com um círculo
            if self.draw_agent:
                radius = self.pix_square_size / 3
                color = 255
                for i in range(self.num_robots):
                    robot_position = self.robots[i].agent_global_position
                    pos_numpy = ((robot_position + 0.5) * self.pix_square_size).astype(int)        
                    color = color - 10
                    pygame.draw.circle(
                        self.canvas,
                        (0, 0, color),
                        pos_numpy,
                        radius,
                    )
                for pos in self.random_robots_positions:
                    pos_numpy = ((pos + 0.5) * self.pix_square_size).astype(int)
                    pygame.draw.circle(
                        self.canvas,
                        (255, 150, 0),  # laranja
                        pos_numpy,
                        radius
                    )

            # Pinta a target com um círculo
            if self.draw_target:
                radius = self.pix_square_size / 3
                pos_numpy = ((self.target_position + 0.5) * self.pix_square_size).astype(int)        
                color = (255, 0, 0)
                pygame.draw.circle(
                    self.canvas,
                    color,
                    pos_numpy,
                    radius,
                )

            # Desenhar a trajetória de cada robô
            if self.draw_trajectory:
                color = 260
                for robo in self.robots:
                    color = color - 10
                    if color < 0: color = 0
                    if len(robo.trajectory) >= 2:
                        for i in range(len(robo.trajectory) - 1):
                            start = robo.trajectory[i]
                            end = robo.trajectory[i + 1]
                            # Converte coordenadas de grid para pixels
                            x1 = int((start[0] + 0.5) * self.pix_square_size)
                            y1 = int((start[1] + 0.5) * self.pix_square_size)
                            x2 = int((end[0] + 0.5) * self.pix_square_size)
                            y2 = int((end[1] + 0.5) * self.pix_square_size)
                            pygame.draw.line(
                                self.canvas,
                                (0, 0, color),
                                (x1, y1),
                                (x2, y2),
                                width=2
                            )

            #Texto com informações do treinamento
            if self.visualization_text:
                self.render_text(f"Target: {self.n_goal_target}", (self.pix_square_size + 5, self.pix_square_size + 5))
                collisions_fix = 0
                collisions_mov = 0
                for i in range(self.num_robots):
                    collisions_fix += self.collision_fix[i]
                    collisions_mov += self.collision_mov[i]
                self.render_text(f"Collision wall: {collisions_fix}", (self.pix_square_size + 5, self.pix_square_size + 20))
                self.render_text(f"Collision robots: {collisions_mov}", (self.pix_square_size + 5, self.pix_square_size + 35))
                self.render_text(f"Current step: {self.current_step}", (self.pix_square_size + 5, self.pix_square_size + 50))                
                if self.inference:
                    number_of_tests = self.parameters["infer"]["number_of_tests"]
                    self.render_text(f"Episode: {int(self.total_step/self.n_steps)+1} / {int(number_of_tests/self.n_steps)}", (self.pix_square_size + 5, self.pix_square_size + 65))
                else:
                    self.render_text(f"Rewards: {round(float(self.reward), 3)}", (self.pix_square_size + 5, self.pix_square_size + 65))
                    total_train_timesteps = self.parameters["train"]["total_train_timesteps"]
                    self.render_text(f"Episode: {int(self.total_step/self.n_steps)+1} / {int(total_train_timesteps/self.n_steps)}", (self.pix_square_size + 5, self.pix_square_size + 80))
            # Draw grid_matrix lines
            if self.grid_lines:
                for g in range(self.n_cells_x + 1):
                    pygame.draw.line(
                        self.canvas,
                        (114, 114, 114),
                        (0, self.pix_square_size * g),
                        (self.window_width, self.pix_square_size * g),
                        width=1,
                    )
                    pygame.draw.line(
                        self.canvas,
                        (114, 114, 114),
                        (self.pix_square_size * g, 0),
                        (self.pix_square_size * g, self.window_height),
                        width=1,
                    )  

            # The following line copies our drawings from `self.canvas` to the visible window
            self.window.blit(self.canvas, self.canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            # We need to ensure that human-rendering occurs at the predefined framerate.
            # The following line will automatically add a delay to keep the framerate stable.
            self.clock.tick(self.metadata["render_fps"])
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.canvas)), axes=(1, 0, 2)
            )

    def close(self):
        pygame.quit()