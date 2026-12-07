# RL in imagination (App. K and L.3)

PPO policies trained only inside SCWM transition models, then scored zero-shot in a real
simulator: RocketSim (an open-source reimplementation of Rocket League's physics) and the real
ViZDoom engine. A state-centric model steps cheaply because it never renders pixels, and its
reward is computed from the state, with no learned reward model. The world models are the
transition-model size ladders, released in [kyutai/SCWM](https://huggingface.co/kyutai/SCWM)
(`transition_ladder_w<W>`, `vizdoom/transition_ladder_w<W>`), together with the trained policies.

## Rocket League (`scripts/rl_imagination/`)

**Task.** *Reach the ball* (`common.py`): from a real moment of play, drive the ego car for 3 s
(30 frames at 10 fps, actions held 100 ms). Reward: progress toward the ball plus +1 at contact
(< 200 uu). In RocketSim, success is the simulator's own contact event. `tasks.py` adds two
harder objectives, `direct` (hit toward the opponent's end) and `power` (hit fast).
36 discrete key combinations; 23 ego-centric state features as observation.

| script | role |
|---|---|
| `starts.py`, `dswm_starts.py` | start windows (train and held-out test) from the corpus |
| `wm_env.py`, `dswm_env.py`, `rs_env.py` | a transition model, the DSWM and RocketSim as batched environments |
| `train.py`, `train2.py` | PPO (identical hyper-parameters for every environment); `train2.py` adds tasks, horizons and resume |
| `validate.py`, `baselines.py`, `task_baselines.py`, `diagnose.py`, `bench_throughput.py` | checks, fixed policies, error decomposition, throughput |
| `analyze.py`, `analyze2.py` | the App. K tables and figure; `analyze2.py` the error decomposition (App. K.3) |
| `viz.py`, `viz2.py`, `viz3.py` | clips |
| `run_node.sh` | sbatch launcher: up to 8 runs per node, one per GPU |

RocketSim is installed outside the project venv (`uv pip install --target <ROOT>/pydeps
rocketsim==2.2.1`); outputs go to `RLIMAG_ROOT` (default `$LOG_ROOT/rl_imagination`). Run from
the repository root with `PYTHONPATH=scripts/rl_imagination:sweeps/paper`:

```bash
python scripts/rl_imagination/starts.py --split train --n 20000 --out $RLIMAG_ROOT/starts_train.pt
python scripts/rl_imagination/starts.py --split test --n 2048 --clips-per-recording 256 --passes 8 --out $RLIMAG_ROOT/starts_test.pt
# compute-matched ladder: 1.5 GPU-h of policy training per model, 3 seeds
ARMS="cm_w256|0|--env wm --width 256 --gpu-hours 1.5 --eval-every-hours 0.05 --iters 100000" \
    sbatch -p $PARTITION --time=4:00:00 scripts/rl_imagination/run_node.sh
python scripts/rl_imagination/analyze.py      # step-matched, cross-evaluation, compute-matched
python scripts/rl_imagination/analyze2.py     # error decomposition (needs diagnose.py), harder tasks, long runs
```

Other arms: step-matched `w<W>` (`--env wm --width W`, `ITERS=250`), `rocketsim` (`--env rs`) and
the DSWM (`--env dswm`). Beyond the paper, `train2.py` also runs longer budgets
(`TRAINER=train2.py`, `--task reach --gpu-hours 5`) and the harder tasks
(`--task direct|power --horizon 50`, on starts drawn with `--horizon 50`).

**Results** (RocketSim success on held-out starts, 3 seeds, 1.5 GPU-h): 13M 42.8%, 197M 47.5%,
983M 41.3%; PPO directly in RocketSim reaches 64%. (Not in the paper: with 5 GPU-h the 197M
model reaches 53%.) The
DSWM does not learn at this budget: it must generate pixels to produce its states. Among model
errors, the ball's response to a touch is the least accurate part at every size.

## ViZDoom (`scripts/vizdoom_rl/`)

**Tasks.** Item pickup within 4 s, and a frag within 5 s (`common.py`), 54 discrete actions. The
real engine is reset to any dataset frame by replaying the episode's generation seed and logged
buttons (`engine.py`, `replay.py`).

| script | role |
|---|---|
| `starts.py`, `wm_env.py`, `real_env.py` | start windows; a transition model and the real engine as environments |
| `train.py`, `train_real.py`, `eval_real.py` | PPO in a world model / in the engine (the ceiling); scoring in the engine |
| `baselines_wm.py`, `diag_walls.py` | fixed policies, wall-crossing diagnostic |
| `analyze.py`, `report.py`, `viz.py`, `ladder_info.py` | tables, figure, clips, parameter counts |
| `rl_node.sbatch`, `run_gpu.sh`, `run_engine.sh`, `wmb.sh` | launchers (submit from `scripts/vizdoom_rl`) |

The ladder is trained by `sweeps/vizdoom/rl_ladder.py`; the engine side runs in the ViZDoom
environment of [data.md](data.md#vizdoom) (`run_engine.sh`).

```bash
cd scripts/vizdoom_rl && mkdir -p logs
sbatch -p $PARTITION --time=2:00:00 --array=0-N rl_node.sbatch <runs file> <wall hours>   # "task width seed checkpoint out" per line
python analyze.py && python report.py      # results.json, then results.md, under VIZDOOM_RL_ROOT
```

**Results** (real-engine success, 1.5 GPU-h, 3 seeds, 1,024 held-out starts):

| world model | item pickup | frag |
|---|---|---|
| 13M | 4.6% | 4.1% |
| 52M | 26.9% | 27.1% |
| 200M | 28.1% | 24.1% |
| 796M | 28.3% | 23.1% |
| PPO in ViZDoom | 30.1% | 23.9% |
| scripted / random | 27.4% / 5.1% | 18.0% / 2.4% |
