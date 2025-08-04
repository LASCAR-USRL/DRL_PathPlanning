import heapq
import numpy as np
import datetime
import json
from torch.utils.tensorboard import SummaryWriter
from environment import SingleAgentEnv

# Função heurística: distância de Manhattan usada pelo A*
#A distância de Manhattan é uma função heurística muito usada no algoritmo A*
#  quando o ambiente é um grid (malha) — como é esse caso.
def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

# Retorna os vizinhos válidos de uma célula, considerando obstáculos
def get_neighbors(pos, grid):
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                  (-1, -1), (-1, 1), (1, -1), (1, 1)]
    neighbors = []
    for dx, dy in directions:
        nx, ny = pos[0] + dx, pos[1] + dy
        if 0 <= nx < grid.shape[0] and 0 <= ny < grid.shape[1]:
            if grid[nx][ny] == 1:
                continue  # célula destino é obstáculo            
            # Se for movimento diagonal, checa corner cutting
            if dx != 0 and dy != 0:
                if grid[pos[0] + dx][pos[1]] == 1 or grid[pos[0]][pos[1] + dy] == 1:
                    continue  # corner cutting detectado            
            neighbors.append((nx, ny))
    return neighbors

# Algoritmo A*: calcula o caminho mais curto de start até goal
def a_star_search(start, goal, grid):
    frontier = [(0, start)]
    came_from = {start: None}
    cost_so_far = {start: 0}

    while frontier:
        _, current = heapq.heappop(frontier)
        if current == goal:
            break
        # Retorna os vizinhos válidos de uma célula, considerando obstáculos
        for neighbor in get_neighbors(current, grid):
            new_cost = cost_so_far[current] + 1
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                # Função heurística: distância de Manhattan usada pelo A*
                priority = new_cost + heuristic(goal, neighbor)
                heapq.heappush(frontier, (priority, neighbor))
                came_from[neighbor] = current

    path = []
    current = goal
    while current != start:
        path.append(current)
        current = came_from.get(current)
        if current is None:
            return []
    path.append(start)
    path.reverse()
    return path

# Converte um delta de posição (dx, dy) em uma ação compatível com o ambiente
def direction_to_action(delta):
    dir_map = {
        (-1, -1): 0,
        (-1,  0): 1,
        (-1,  1): 2,
        ( 0, -1): 3,
        ( 0,  1): 4,
        ( 1, -1): 5,
        ( 1,  0): 6,
        ( 1,  1): 7,
    }
    return dir_map.get(delta, None)

# Executa o planejamento A* e registra no TensorBoard
def main():
    with open("parameters.json", "r") as f:
        parameters = json.load(f)
    total_steps = parameters["infer"]["number_of_tests"]
    num_robots = parameters["agent"]["num_robots"]

    date_time = datetime.datetime.now().isoformat().replace(":", "_").replace(".", "_")
    writer = SummaryWriter(f"runs/a_star_{date_time}")

    env = SingleAgentEnv(inference=True)

    step_counter = 0
    collisions_wall = {i: 0 for i in range(num_robots)}
    collisions_robots = {i: 0 for i in range(num_robots)}
    path_len_robots = []
    goal_target_values = []
    n_terminated = 0
    total_collision_wall = 0
    total_collision_robots = 0

    while step_counter < total_steps:
        obs, _ = env.reset()

        grid = env.grid_matrix
        start_pos = env.robots[0].agent_global_position
        goal_pos = env.target_position
        start = tuple(start_pos.astype(int))
        goal = tuple(goal_pos.astype(int))

        # Algoritmo A*: calcula o caminho mais curto de start até goal
        path = a_star_search(start, goal, grid)
        steps_this_episode = 0
        reached_goal = False

        for i in range(1, len(path)):
            if step_counter >= total_steps:
                break

            prev = path[i - 1]
            curr = path[i]
            delta = (curr[0] - prev[0], curr[1] - prev[1])
            # Converte um delta de posição (dx, dy) em uma ação compatível com o ambiente
            action = direction_to_action(delta)

            if action is not None:
                obs, reward, terminated, truncated, info = env.step([action])
                steps_this_episode += 1
                step_counter += 1

                for i in range(num_robots):
                    if (info[i]["wall_collision"] + total_collision_wall) > collisions_wall[i]:
                        collisions_wall[i] += 1
                    elif info[i]["wall_collision"] == 0:
                        total_collision_wall = collisions_wall[i]
                    
                    if (info[i]["robots_collision"] + total_collision_robots) > collisions_robots[i]:
                        collisions_robots[i] += 1
                    elif info[i]["robots_collision"] == 0:
                        total_collision_robots = collisions_robots[i]
                path_len_robots.append(info[0]["path_lenght_mean"])

                info_metrics = ['wall_collision', 'robots_collision', 'path_lenght_mean', 'goals_target']
                for metric in info_metrics:
                    value = env.robots[0].get_information()[metric]
                    writer.add_scalar(f'Metrics/{metric}', value, step_counter)

                goal_value = env.robots[0].get_information()["goals_target"]
                if goal_value > 0:
                    goal_target_values.append(goal_value)

                if terminated or truncated:
                    n_terminated += 1

                if truncated:
                    break
            else:
                break

    writer.flush()
    writer.close()
    env.close()

    print("\n")
    for i in range(num_robots):
        print(f"COLLISIONS wall{i}: {collisions_wall[i]}")
        print(f"COLLISIONS robots{i}: {collisions_robots[i]}")
    print(f"Number of Terminated: {n_terminated}")
    print(f"PATH LEN MEAN: {round(np.mean(path_len_robots),3)}")
    print(f"PATH LEN STD: {round(np.std(path_len_robots),3)}")
    print(f"GOAL TARGET MEAN: {round(np.mean(goal_target_values), 3)}")
    print(f"GOAL TARGET STD: {round(np.std(goal_target_values), 3)}") 

if __name__ == "__main__":
    main()