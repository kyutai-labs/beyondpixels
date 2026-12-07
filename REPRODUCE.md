# Reproducing the paper

Each table, figure and appendix item maps to the sweep that trains it, the sweep that scores it,
its compute, and where its results land. Each sweep's docstring has the details (arms,
protocol, inputs, outputs). `sweeps/paper/_paper.py` holds the shared paths.

## Running a sweep

Each sweep in `sweeps/paper/` and `sweeps/vizdoom/` is a
[launcheon](https://github.com/kyutai-labs/launcheon) grid of Slurm jobs. Launch it from a clone
the compute nodes can see, after `pixi install && uv sync --all-packages`:

```bash
S=sweeps/paper/t1_eval.py
uv run python $S cmd                    # print the command of each experiment
uv run python $S submit                 # submit them as one Slurm job array (--dry_run: print the script)
uv run python $S status                 # Slurm state of each experiment; `log -10`: last lines of each log
uv run python $S filter arm = scwm cmd  # select experiments (also `select 0 run`: run one here)
```

- **Stages and arms.** Multi-stage sweeps read an environment variable (e.g.
  `ROLESYNTH_STAGE=mixes`). Run the stages in the order listed. Some sweeps take an arm as
  their first argument (`sf_compare.py dmd_scwm submit`).
- **Outputs.** Each run writes to `$LOG_ROOT/<sweep>/<hash>/`. The hash is computed from the
  run's arguments, and a run whose directory exists is skipped. `--resume` relaunches into it
  and `--overwrite` replaces it.
- **Checkpoints.** Eval sweeps score the released checkpoints (`PAPER_CHECKPOINTS`, written
  `hf:<key>`), downloaded on first use. `PAPER_CKPTS=retrained` scores the runs of the training
  sweeps instead. Unreleased checkpoints (the ablation arms) need it.
- **Environment.** `DATA_ROOT`, `LOG_ROOT`, `PARTITION`, `SLURM_MEM`, `WANDB_MODE` (see
  [Environment](#environment)). Training sweeps also launch their in-training eval jobs on saved
  checkpoints (`<sweep> eval status`, `eval_at <step>`).

**Compute** is in H100 GPU-hours, estimated from the paper runs. "CPU" means no GPU.

Scoring needs the DINOv3 hub code and the Inception and I3D feature networks in the torch hub
directory (`~/.cache/torch/hub`). Fetch them once:

```bash
uv run python -c "import torch; torch.hub.list('facebookresearch/dinov3', trust_repo=True); from pytorch_fid.inception import fid_inception_v3; fid_inception_v3()"
wget -P ~/.cache/torch/hub/checkpoints https://github.com/songweige/TATS/raw/main/tats/fvd/i3d_pretrained_400.pt
```

## Environment

Paths and settings come from the environment:

| variable | what | default |
|---|---|---|
| `DATA_ROOT` | datasets ([docs/data.md](docs/data.md)) | `data/` |
| `LOG_ROOT` | new runs, `<LOG_ROOT>/<sweep>/<run hash>/` | `runs/` |
| `CKPT_ROOT` | optional local copy of the release, one directory per key, read before the Hub | unset |
| `HF_HOME`, `HF_HUB_OFFLINE` | the Hugging Face cache; `1` reads the cache only | `~/.cache/huggingface` |
| `DINOV3_WEIGHTS_DIR` | the DINOv3 weights | `~/.cache/torch/hub/checkpoints` |
| `PARTITION`, `SLURM_MEM` | Slurm partition and memory per job, for the sweeps | `gpu`, `1760G` |
| `WANDB_MODE`, `WANDB_ENTITY` | Weights & Biases logging | `offline`, your default |

## Released checkpoints

Each checkpoint has a release key. On first use it downloads from the Hub into the Hugging Face
cache, and its sha256 is checked against the repo's `manifest.json`. Every loader and every
`--checkpoint` flag accepts `hf:<key>`:

```bash
uv run python -m training.hub --list                                       # every key and where it lives
uv run python -m training.hub transition_tf_delta renderer_ego_ball_rope   # prefetch (or --all)
```

| key | model |
|---|---|
| `transition_tf_delta`, `renderer_ego_ball_rope` | SCWM transition model and renderer (Table 1) |
| `dswm_rel_rope`, `vwm_seed91011` | DSWM, VWM (Table 1) |
| `codec`, `codec_gan_decoder` | the video codec and its GAN-fine-tuned decoder (`--decoder-checkpoint hf:codec_gan_decoder`) |
| `transition_ladder_w{256,...,2304}` | the transition-model size ladder, 13M-983M (Figure 3) |
| `policy_{rosc,synth_rosc,synth_zoo,rosc_synth_rosc,rosc_synth_zoo}` | the policy-bias transition models (Figure 5) |
| `dswm_f3_paired_states` | the DSWM that learned MAGNET and HOVER |
| `vizdoom/{codec,transition,renderer,dswm,vwm}`, ... | the ViZDoom models |

To roll out a model and score it under the Table 1 protocol without Slurm, run on one 8-GPU node
(this needs the Rocket Science test split, see [docs/data.md](docs/data.md)):

```bash
uv run torchrun --nproc_per_node=8 scripts/eval_physical_wm_renderer.py hf:renderer_ego_ball_rope \
    --wm-checkpoint hf:transition_tf_delta --actions ego --clips test --seed 0 --output-dir out/scwm
```

## Order

```
s0_codec ─▶ s0_latents ─┬─▶ t1_vwm ──────────┐
                        ├─▶ t2_renderer ─────┤
                        └─▶ t3_dswm ─────────┼─▶ t1_eval, t1_dswm_eval, appg, fig5, fig3_eval_30s
t2_transition ──────────────▶ t5_self_forcing┘
rolesynth_data ─▶ fig4_policy_train ─▶ fig4_cross_eval, fig4_counterfactual
```

Step 0 is only needed to rebuild from scratch. The released codec is the default
(`PAPER_CODEC` / `PAPER_TRAIN_LATENTS` point at other codecs and latent stores).

## Step 0: shared inputs

| Item | Sweep | Compute | Results |
|---|---|---|---|
| Codec | `s0_codec.py` | 1 node, 250k steps | `s0_codec/<run>/checkpoint-250000` |
| Latent store | `s0_latents.py` | ~5 h on 2 nodes | set `PAPER_TRAIN_LATENTS` to it |
| RoLeSynth data (Section 3.3, Figure 5, App. H.3) | `rolesynth_data.py`, `ROLESYNTH_STAGE=generate`, then `mixes` | CPU | `ROLESYNTH_DATA=v7` (default) reads the released engine-v7 data, `regenerated` these runs, `paper` the v6 data of the paper's models (not released) |

## Main paper

| Item | Train | Evaluate | Compute | Results |
|---|---|---|---|---|
| Figure 1 (SCWM rollout) | `t2_renderer.py` arm `ego_ball` | `fig1_rollout.py` | ~1 | `fig1_rollout/<run>/clip2/figure.tex` |
| Table 1, SCWM (9.59 / 89.9) | `t2_transition.py` arm `tf_delta`, `t2_renderer.py` arm `ego_ball` | `t1_eval.py` arm `scwm` | 45 + 300 + 3 x 16 | `t1_eval/<run>/results.json`; table: `scripts/figures/eval_table.py` |
| Table 1, VWM (10.35 / 102.7: 3 training runs x 3 sampling seeds) | `vwm_seeds.py` | `t1_vwm_seeds_eval.py` (paper mode: the released run C, 10.20 / 100.5; all three under `PAPER_CKPTS=retrained`) | 3 x 1150 + 9 x 16 | `t1_vwm_seeds_eval/<run>/results.json` |
| Table 1, DSWM (10.93 / 102.0) | `t3_dswm.py` arm `rel_rope` | `appg_cache_noise.py` arm `val_rel_rope`, then `t1_dswm_eval.py` (state re-noise 0.3) | 1350 + 11 + 3 x 16 | `t1_dswm_eval/<run>/results.jsonl` |
| Table 2 (renderer RoPE; transition training) | `t2_renderer.py`, 4 arms; `t2_transition.py`, 3 arms | `t1_eval.py` arms `gt_*`, `scwm*` | 4 x 300 + 3 x 45 + evals 3 x 16 per arm | `t1_eval/<run>/results.json` |
| Table 3 (DSWM state encoding) | `t3_dswm.py`, 4 arms | `appg_cache_noise.py` arms `val_*`, then `t1_dswm_eval.py` | 4 x 1350 + 4 x (11 + 3 x 16) | `t1_dswm_eval/<run>/results.jsonl` |
| Figure 3 (size ladder) | `fig3_transition_ladder.py` (`LADDER=narrow`, then `wide`), `fig3_vwm_ladder.py` | `fig3_eval_30s.py` | ~2400 | `fig3_eval_30s/<run>/results.json`; figure: `scripts/figures/fig3.py` |
| Figure 3 right, Figure 4 (step cost), Section 4.1 | — | `efficiency.py` | ~16 | bench JSONs; `scripts/figures/fig3.py` |
| Latency and memory | — | `latency.py` | <= 64 | bench JSONs; `scripts/figures/latency.py --bench-dir $LOG_ROOT/latency` |
| Figure 5 left, middle-top (definitions: Table 17) | `rolesynth_data.py` | `fig4_data_stats.py`, `FIG4_STATS_STAGE=collect`, then `report` | CPU | `fig4_data_stats/<run>/results.json`; figure: `scripts/figures/fig4.py` |
| Figure 5 middle-bottom (counterfactual inputs) | `fig4_policy_train.py` arm `synth_zoo` | `fig4_counterfactual.py`, `FIG4_CF_STAGE=bank`, `dump`, `score` | ~64 | `fig4_counterfactual/<run>/results.json` |
| Figure 5 right (cross-source) | `fig4_policy_train.py`, 5 arms (released as `policy_*`) | `fig4_cross_eval.py`, 15 cells | 430 + 60 | `fig4_cross_eval/<cell>/results.json`; `scripts/figures/fig4.py` |
| Figure 6, Section 4.4 | `t3_dswm.py` | `fig5_uncertainty.py` | ~16 | `fig5_uncertainty/<run>/dump/`; figures: `scripts/figures/fig5.py` |

## Appendix

| Item | Train | Evaluate | Compute | Results |
|---|---|---|---|---|
| App. D, Tables 5-6 (size ladder at 12 s) | as Figure 3 | `fig3_eval_30s.py` (12 s rows) | as Figure 3 | `fig3_eval_30s/<run>/results.json` |
| App. D, Table 7 (trained-through self-forcing) | `t5_self_forcing.py` (k = 8, 20) | `t5_eval.py`, `SCORE=video`, then `states` | 1 node per arm, ~8-15 h | `t5_eval/<run>/results.json` |
| App. E, Table 8 (codec floor) | — | `codec_floor.py` | ~1 node-h per mode | `codec_floor/<run>/results.jsonl` |
| App. E, Table 8 (decoder), Rocket League | `decoder_study.py`, `FID_STAGE=decoder`, `decoder_ctrl` | `decoder_study.py` `codec`, `dec_floor`, `fixes`; codec floor (5.87 / 30.3): `codec_floor.py`; DSWM: `DECODER=<ckpt> t1_dswm_eval.py`; the VWM row was the original single checkpoint (`t1_vwm.py`); `vwm` now resolves to the released run C | ~2 per decoder + evals | [below](#the-gan-decoder) |
| App. E, Table 8 (decoder), ViZDoom | `scripts/finetune_decoder_gan.py` on the Doom codec | `sweeps/vizdoom/decoder_doom.py` | as above | [below](#the-gan-decoder) |
| App. F, Table 9 (DSWM retrains, VWM seeds) | `dswm_ablations.py`, `dswm_size_matched.py`; SCWM self-forcing: `t5_self_forcing.py`; VWM seeds: `vwm_seeds.py` | `dswm_ablations_eval.py`, `t1_eval.py` arm `scwm`, `sf_scwm_eval.py` (k = 8, 20), `t1_vwm_seeds_eval.py` | 6 x 1350 training + evals ~8-16 per arm and seed | `results.jsonl` / `results.json` |
| App. F, Table 10 (self-forcing across model types) | parents `vwm_seeds.py`, `dswm_size_matched.py`; `sf_compare.py <arm>` (`ctx_scwm`, `ctx_dswm`, `ctx_vwm`, `dmd_scwm`, `dmd_dswm`), `sf_dmd_vwm.py`, `sf_dswm_vwm.py {dswm,vwm}` | `sf_compare_eval.py {scwm,dswm,vwm}`, `sf_eval.py {dswm,vwm}` | context 10k steps, DMD 6k iterations, 1-2 nodes each | `results.jsonl` / `results.json` |
| App. F (sampler settings) | parents `vwm_seeds.py`, `dswm_size_matched.py` | `sampler_sweep_scwm_vwm.py`, `sampler_sweep_dswm.py` (guidance: see the header; real guidance in `decoder_study.py` `FID_STAGE=sampler`) | ~16 per arm and seed | `results.json` / `results.jsonl` |
| App. G.2, Table 11 (RoLeSynth vs RocketSim) | — | `appe2_rocketsim.py`, `APPE2_STAGE=validation`, then `table6` (`uv sync --extra rocketsim`) | CPU | table: `scripts/figures/appe2_rocketsim.py --run <run dir>` |
| App. G.4 (RoLeSynth as a world model) | — | `appe4_rolesynth_as_wm.py`, `APPE4_STAGE=calibrate`, then `eval` | 1 node per job | table: `scripts/figures/appe4_table.py` |
| App. H.1, Table 12, SCWM (MAGNET / HOVER) | `rolesynth_data.py` `abilities`, `ability_mixes`; `appf1_scwm_abilities_train.py` `APPF1_STAGE=base`, then `k20` | `appf1_scwm_abilities_probe.py` | ~86 + ~160 | `probe.json`; table: `scripts/figures/appf1_scwm_table.py` |
| App. H.2, Table 13 (60 fps) | `appf2_fps.py`, `APPF2_STAGE=generate`, `mixes`, `train` | `appf2_fps.py` `eval`, `bench` | train ~380; eval and bench ~1 node-h each | `fps_quality.json`; table: `scripts/figures/appf2_fps.py` |
| App. H.3, Table 14 (DSWM: paired + state-only) | `appf3_mixed_v2.py` (arms `paired_states`, `paired_only`), control `appf3_mixed_v2_control.py` | `appf3v2_eval.py` (Table 1 protocol), `appf3v2_abilities.py` (ability probes), `appf3_ability_physics.py` (`MODE=rolesynth`, `absent`, `video`) | 2 nodes x ~3 days per arm | `results.jsonl`, `abilities.json`; table: `scripts/summarize_ability_physics.py` |
| App. H.4, Table 15 (supervision study) | `supervision_sweep.py` (21 runs, 100k steps; splits: `scripts/split_index_by_match.py`) | `supervision_eval.py`; VWM baseline at 100k: `vwm_seeds.py` + `vwm_100k_eval.py` | 2 nodes per run | `results.jsonl` |
| App. I, Figure 8 (cache re-noise level) | — | `appg_cache_noise.py` | ~9 per `val_*` arm, ~36 per grid arm | `noise_sweep.jsonl`; `scripts/plot_dual_stream_noise_sweep.py` |
| App. J, Table 16 (DSWM as a state estimator) | as Figure 6 | `fig5_uncertainty.py` | ~16 | as Figure 6 |
| App. K, Table 18, Figure 9 (RL in imagination, Rocket League) | `fig3_transition_ladder.py`, then `scripts/rl_imagination/` | RocketSim | see [docs/rl_imagination.md](docs/rl_imagination.md) | `analyze.py`, `analyze2.py` |
| App. L.1-L.2, Table 19 (ViZDoom data and models) | `vizdoom_data/`, `sweeps/vizdoom/` | `sweeps/vizdoom/p1_eval.py` | see [docs/data.md](docs/data.md#vizdoom) | |
| App. L.3, Table 20 (RL in imagination, ViZDoom) | `sweeps/vizdoom/rl_ladder.py`, then `scripts/vizdoom_rl/` | the real engine | see [docs/rl_imagination.md](docs/rl_imagination.md#vizdoom-scriptsvizdoom_rl) | `report.py` |

## Evaluation protocol

All Table 1-3 numbers use one rollout protocol: 240 held-out test windows, an 80-frame (4 s)
prompt, 240 generated frames (12 s) at 20 fps, 10 sampler steps, no guidance (renderer guidance
1.0), the same codec and windowed decode, ego actions only, and sampling seeds 0, 1, 2.

- **Clips.** `neural_renderer/eval_clips/test.json` lists the 240 windows
  (`scripts/build_eval_clips.py` rebuilds it). Global batch `b` samples under
  `batch_seed(seed, b)`, so the numbers are the same on 8 GPUs as on 16, and
  `scripts/figures/eval_table.py` refuses to mix results that scored different clips.
- **Settings** come from `neural_renderer.metrics.eval_config`. Each model's saved config must
  agree with it on the test index, arenas, replay cut and state layout (asserted).
- **Metrics.** gFID / gFVD / gFDD / DINO drift / gPSNR: `neural_renderer.metrics.RolloutImageMetrics`.
  State errors: `training.validation.state_metrics.raw_state_errors`. Sampling noise alone is
  about ±0.01 gFID and checkpoint-to-checkpoint noise about ±0.04.
- **DSWM state re-noise** is 0.3. `appg_cache_noise.py` (arms `val_*`) redoes the choice on
  validation clips, and `t1_dswm_eval.py` reports each DSWM at that level, at 0.3 and at 0.

## The GAN decoder

Generated-frame quality is limited mostly by the codec decoder, which blurs uncertain latents.
`scripts/finetune_decoder_gan.py` fine-tunes the decoder only (L1 + LPIPS + 0.1 hinge GAN with a
frozen DINOv3-S discriminator, DiffAugment, latent-noise augmentation; 6,000 steps on Rocket
League, 4,000 on ViZDoom). The encoder, the latents and the world models are unchanged, and the
new decoder is a drop-in (`--decoder-checkpoint hf:codec_gan_decoder`). It roughly halves gFID
for every model (Table 8). The same fine-tune without the adversarial term barely helps (codec
floor 5.87 to 5.45, against 0.63 with it).

```bash
FID_STAGE=decoder uv run python sweeps/paper/decoder_study.py submit       # also decoder_ctrl (no-GAN control)
FID_STAGE=codec|dec_floor|fixes uv run python sweeps/paper/decoder_study.py submit
DECODER=<decoder ckpt> uv run python sweeps/paper/t1_dswm_eval.py submit
FID_DOOM_STAGE=floor|models|dswm FID_DOOM_DECODER=<doom decoder> uv run python sweeps/vizdoom/decoder_doom.py submit
```

## Differences from the paper runs

- **Released checkpoints.** Table 1 uses the checkpoints the release sweeps trained
  (`t2_transition.py`, `t2_renderer.py`, `t3_dswm.py`, `vwm_seeds.py`). These are the released
  ones. Table 8, the App. F self-forcing parents and DSWM retrains (Tables 9-10) and the sampler
  sweep (App. F) were measured on the original Table 1 checkpoints. Their sweeps now resolve to
  the released ones, so rerunning them gives close but not identical numbers (SCWM: 9.62 / 86.5
  on the original checkpoint, 9.59 / 89.9 on the released one).
- **VWM.** Table 1 pools three training runs (10.35 / 102.7). Only run C is released, so paper
  mode scores it alone (10.20 / 100.5). Table 8's VWM row and Figure 3's 2048 rung were the
  original single VWM, which is not released. Paper mode uses run C there too.
- **RoLeSynth engine.** The released data is engine v7. The paper's models were trained on v6
  data, which is not released, so retraining on the released data moves the Figure 5 and
  App. H.3 numbers slightly. App. G.2's RoLeSynth car column was measured on the pre-v6 engine,
  and the table script prints both.
- **Figure 3, Tables 5-7, Section 4.1** were first measured on an earlier stack (20 fps
  transition model, older codec and renderer). The sweeps run them on the Table 1 models, where
  the ladder spans 13M-983M.
- **Figure 5, "1.6x physics"** is the motion-cloud Fréchet distance (`fig4.py --physics frechet`).
  The caption's ego next-frame error gives 1.10x.
- **Figure 6 / App. J** were submitted with an earlier DSWM probed "blind" (every cached state at
  pure noise). The Table 1 DSWM is read "sighted". The sweep runs both.
- **App. G.4 and H.1 (SCWM), F.2** were measured on earlier checkpoints that the current models
  cannot load. Their sweeps retrain on the current stack.
