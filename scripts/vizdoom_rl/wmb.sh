#!/bin/bash
# WM baselines + same-actions of a width's final policies: wmb.sh <width> <checkpoint>
R=${VIZDOOM_RL_ROOT:-${LOG_ROOT:-runs}/vizdoom/rl_imagination}
W=$1; CK=$2; SA=""
for t in nav combat; do for s in 0 1 2; do f=$R/runs/$t/w${W}_s$s/policy_final.real.json; [ -f $f ] && SA="$SA $t:$f"; done; done
cd "$(dirname "$0")" && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ./run_gpu.sh baselines_wm.py --checkpoint $CK --tag w$W --same-actions $SA --out $R/baselines/wm_w$W.json ${@:3}
