from stable_baselines3 import PPO
from environment import SingleAgentEnv
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
import json
import zipfile
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import datetime

# Carregar parâmetros
with open("parameters.json", "r") as parameters_file:
    parameters = json.load(parameters_file)
trained_model_path = parameters["infer"]["trained_model_path"]
number_of_tests = parameters["infer"]["number_of_tests"]
num_robots = parameters["agent"]["num_robots"]
visualization = parameters["visualization"]["visualization"]
vecnorm_path = parameters["train"].get("vecnorm_path", "")

# Extrair o modelo treinado do arquivo zip
with zipfile.ZipFile(trained_model_path, 'r') as zip_ref:
    zip_ref.extractall(".")

# Criar o ambiente com múltiplos robôs
raw_env = DummyVecEnv([lambda: SingleAgentEnv(inference=True)])
vecnorm = VecNormalize.load(vecnorm_path, raw_env)
vecnorm.training = False
vecnorm.norm_reward = False

# Carregar modelo treinado com VecNormalize
model = PPO.load(trained_model_path, env=vecnorm)

# Configurar TensorBoard
date_time = datetime.datetime.now().isoformat().replace(":", "_").replace(".", "_")
writer = SummaryWriter(f"runs/ppo_test_{date_time}")

# Inicializar variáveis para coletar dados
collisions_wall = {i: 0 for i in range(num_robots)}
collisions_robots = {i: 0 for i in range(num_robots)}
path_len_success = []
goal_target_values = []
n_terminated = 0

# Resetar o ambiente e pegar observação original (não normalizada)
obs_raw = raw_env.reset()
obs = obs_raw[0] if isinstance(obs_raw, (list, tuple, np.ndarray)) else obs_raw

# Iniciar episódio
for step in range(number_of_tests):
    actions = []

    # Para cada robô, preparar a entrada no formato compatível com a política treinada com 1 robô
    for i in range(num_robots):
        single_obs = {
            "laser_map_robot0": obs[f"laser_map_robot{i}"],
            "relative_position_target0": obs[f"relative_position_target{i}"]
        }

        # Normalizar observação individualmente
        single_obs_normalized = vecnorm.normalize_obs(single_obs)
        action, _ = model.predict(single_obs_normalized, deterministic=True)
        actions.append(action[0])

    obs_vec_raw, reward, done, info = raw_env.step([actions])
    obs = obs_vec_raw[0] if isinstance(obs_vec_raw, (list, tuple, np.ndarray)) else obs_vec_raw
    if visualization:
        raw_env.render()

    # Salvar caminho SOMENTE se algum robô atingiu o alvo
    if any(info[0][i]["goals_target"] > 0 for i in range(num_robots)):
        path_len_success.append(info[0][0]["path_lenght_mean"])
        goal_target_values.append(info[0][0]["goals_target"])

    # Métricas para TensorBoard
    for i in range(num_robots):
        if info[0][i]["wall_collision"] > collisions_wall[i]:
            collisions_wall[i] += 1
        if info[0][i]["robots_collision"] > collisions_robots[i]:
            collisions_robots[i] += 1

    info_metrics = ['wall_collision', 'robots_collision', 'path_lenght_mean', 'goals_target']
    for metric in info_metrics:
        writer.add_scalar(f'Metrics/{metric}', info[0][0][metric], step)

    if done[0]:
        obs = raw_env.reset()
        if isinstance(obs, (list, tuple, np.ndarray)):
            obs = obs[0]
        n_terminated += 1
raw_env.close()
writer.close()

# Exibir os resultados coletados
print("\n=== Resultados ===")
for i in range(num_robots):
    print(f"COLLISIONS wall r{i}: {collisions_wall[i]}")
    print(f"COLLISIONS robots r{i}: {collisions_robots[i]}")
print(f"Number of Terminated Episodes: {n_terminated}")
print(f"PATH LEN MEAN (target only): {round(np.mean(path_len_success),3)}")
print(f"PATH LEN STD (target only): {round(np.std(path_len_success),3)}")
print(f"GOAL TARGET MEAN: {round(np.mean(goal_target_values), 3)}")
print(f"GOAL TARGET STD: {round(np.std(goal_target_values), 3)}")