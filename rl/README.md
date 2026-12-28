# Craftax RL

Четыре алгоритма для `Craftax-Symbolic-v1` (`ppo_rnn`, `ppo_ssm`, `ppo_hierarchical`, `ppo_rnn_goexplore`), просмотрщик в Pygame и автогенерация графиков обучения и тестирования для MacBook M4 и AutoDL A800 80GB.

## Локальный запуск (MacBook M4)

```bash
cd /Users/dmitryromanov/Desktop/Craftax
source .venv/bin/activate

# Обучение (в конце автоматически сохранится train_curves.png):
python -m rl.ppo_rnn --config configs/local_smoke.yaml
python -m rl.ppo_ssm --config configs/local_smoke.yaml
python -m rl.ppo_hierarchical --config configs/local_smoke.yaml
python -m rl.ppo_rnn_goexplore --config configs/local_smoke.yaml

# Тестовая оценка чекпоинтов и графики (Score, этажи, топ ачивок):
python -m rl.eval_agent \
  --checkpoints runs/local_smoke/ppo_rnn_seed0/best \
  --episodes 32 --max-steps 2000 --out runs/local_smoke/eval_plots.png

# Сводные графики обучения и тестирования по всей папке runs:
python -m rl.plot_results --runs-dir runs/local_smoke

# Интерактивный просмотр действий агента (+ опция --record demo.gif):
python -m rl.view_agent --checkpoint runs/local_smoke/ppo_rnn_seed0/best --fps 10
```

## Запуск на AutoDL (A800 80GB)

```bash
cd /root/autodl-tmp
source /etc/network_turbo
git clone <ВАШ_GITHUB_URL> Craftax
cd Craftax

bash autodl/setup_autodl.sh
tmux new -s craftax

# Один алгоритм (обучение + train_curves.png + eval_plots.png + автовыключение):
bash autodl/run_experiment.sh ppo_rnn configs/autodl_a800_1b.yaml 0 --auto-shutdown

# Все 4 алгоритма + общие графики сравнения train_comparison и eval_comparison:
bash autodl/run_all_a800.sh 0 --auto-shutdown
```
