from rl.config import load_config_from_cli
from rl.trainer import run_training

if __name__ == "__main__":
    run_training(load_config_from_cli(algo="ppo_rnn_goexplore"))
