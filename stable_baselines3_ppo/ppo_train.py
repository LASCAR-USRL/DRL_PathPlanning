import os
import json
import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from environment import SingleAgentEnv  # Certifique-se de que o nome do arquivo está correto
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
#from stable_baselines3.common.vec_env import SubprocVecEnv
from torch.utils.tensorboard import SummaryWriter

# Carregar parâmetros
with open("parameters.json", "r") as parameters_file:
    parameters = json.load(parameters_file)

total_timesteps = parameters["train"]["total_train_timesteps"]
learning_rate = parameters["train"]["learning_rate"]
n_steps = parameters["train"]["n_steps"]
batch_size = parameters["train"]["batch_size"]
n_epochs = parameters["train"]["n_epochs"]
gamma = parameters["train"]["gamma"]
clip_range = parameters["train"]["clip_range"]
gae_lambda = parameters["train"]["gae_lambda"]
verbose = parameters["train"]["verbose"]
state_dict_path = parameters["train"].get("state_dict_path", "")
vecnorm_path = parameters["train"].get("vecnorm_path", "")

# Configuração do TensorBoard
date_time = datetime.datetime.now().isoformat()
date_time = date_time.replace(":", "_")
date_time = date_time.replace(".", "_")
tensor_board_name = f"PPO_train_{date_time}"
writer = SummaryWriter(f"runs/{tensor_board_name}")

# Variável de controle para verificar se o modelo foi inicializado
model_initialized = False

# Crie o ambiente
env = SingleAgentEnv()

# Verifique se o ambiente está funcionando corretamente
check_env(env)

# Definir hiperparâmetros personalizados (opção de diminuir: lambda f: learning_rate * f )
custom_hyperparameters = {
    'learning_rate': learning_rate,
    'n_steps': n_steps,
    'batch_size': batch_size,
    'n_epochs': n_epochs,
    'gamma': gamma,
    'clip_range': clip_range,
    'gae_lambda': gae_lambda,
    'verbose': verbose
}

# Cria o ambiente bruto
env = DummyVecEnv([lambda: SingleAgentEnv()])

# Carrega VecNormalize
if os.path.exists(vecnorm_path):
    env = VecNormalize.load(vecnorm_path, env)
    print(f"VecNormalize carregado de {vecnorm_path}")
else:
    env = VecNormalize(env, norm_obs=True, norm_reward=True)
    print("Novo--->VecNormalize criado.")

# Verificar se há um modelo existente para ser carregado
if state_dict_path and os.path.exists(state_dict_path):
    model = PPO.load(state_dict_path, env, **custom_hyperparameters)
    print(f"Modelo carregado de {state_dict_path}")
else:
    # Crie o modelo PPO usando MultiInputPolicy com hiperparâmetros personalizados
    model = PPO("MultiInputPolicy", env, **custom_hyperparameters)
    print(f"Novo--->Criando Modelo PPO usando MultiInputPolicy.")

# Após inicializar o modelo, alterar a variável de controle
model_initialized = True

class TensorboardCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(TensorboardCallback, self).__init__(verbose)
        self.writer = SummaryWriter(f"runs/{tensor_board_name}")

    def _on_step(self) -> bool:
        original_env = self.training_env.envs[0]  # acesso direto ao ambiente real

        info_metrics = ['wall_collision', 'robots_collision', 'path_lenght_mean', 'goals_target', 'rewards', 'reward_mean' ]
        for metric in info_metrics:
            value = original_env.robots[0].get_information()[metric]
            self.writer.add_scalar(f'Metrics/{metric}', value, self.num_timesteps)

        custom_metrics = ['path_lenght_mean', 'wall_collision', 'robots_collision', 'goals_target', 'reward_mean' ]
        for metric in custom_metrics:
            value = original_env.robots[0].get_information()[metric]
            self.logger.record(f'custom/{metric}', value)

        train_metrics = ['approx_kl', 'entropy_loss', 'explained_variance', 'loss', 'policy_gradient_loss', 'value_loss']
        for metric in train_metrics:
            value = self.logger.name_to_value.get(f'train/{metric}', 0)
            self.writer.add_scalar(f'train/{metric}', value, self.num_timesteps)

        return True

    def _on_training_end(self) -> None:
        self.writer.close()

# Antes de executar qualquer passo, verificar se o modelo está inicializado
if not model_initialized:
    raise RuntimeError("O modelo ainda não foi inicializado.")

# Treinamento do modelo
tensorboard_callback = TensorboardCallback()
model.learn(total_timesteps=total_timesteps, callback=tensorboard_callback)

# Fechar o escritor do TensorBoard
writer.close()

# Salve o modelo
date_time = datetime.datetime.now().isoformat()
date_time = date_time.replace(":", "_")
date_time = date_time.replace(".", "_")
run_name = f"PPO_train_{parameters['map']['map_name']}_{date_time}"
# Salve o modelo PPO
model.save(f"trained_models/{run_name}")
# Salve o VecNormalize (muito importante para inferência correta)
env.save(f"vec_normalize/{run_name}_vecnormalize.pkl")