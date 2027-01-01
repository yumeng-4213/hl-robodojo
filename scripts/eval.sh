#!/bin/bash
# Evaluate one program on one RoboDojo task: the program runs on the CPU, the simulator on one GPU.
#
#   ROBODOJO=/path/to/RoboDojo SIM_ENV=<conda env of the simulator> \
#     bash scripts/eval.sh general|task <task> <seed> <episodes> [gpu] [port]
#
# "general" uses GenKit for every task, "task" uses the program written for that task. Run scripts/install.py first.
# ENVS (default 5) is the number of simulated scenes that run side by side, if your RoboDojo version supports it.
set -eu
KIND=$1; T=$2; SEED=$3; N=$4; GPU=${5:-0}; PORT=${6:-27000}
: "${ROBODOJO:?path of the RoboDojo checkout}" "${SIM_ENV:?conda env of the simulator}"
X=$ROBODOJO/XPolicyLab; POL=GenKit; [ "$KIND" = task ] && POL=HL_$T
[ -d "$X/policy/$POL" ] || { echo "$POL is not installed, see scripts/install.py"; exit 1; }
TAG=${TAG:-${KIND}_${T}_s${SEED}_$(date +%m%d_%H%M%S)}; LOG=${LOG:-$PWD/runs/$TAG}; mkdir -p "$LOG"

cd "$X/policy/$POL"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HL_LOG=$LOG HL_TASK=$T PYTHONPATH=$ROBODOJO:$X \
  python "$X/setup_policy_server.py" --config_path deploy.yml --overrides port="$PORT" host=0.0.0.0 bench_name=RoboDojo \
  task_name="$T" ckpt_name="$TAG" env_cfg_type=arx_x5 seed="$SEED" policy_name="$POL" action_type=joint > "$LOG/server.log" 2>&1 &
S=$!; trap 'kill $S 2>/dev/null || true' EXIT
for _ in $(seq 90); do (exec 3<>"/dev/tcp/localhost/$PORT") 2>/dev/null && break; kill -0 $S 2>/dev/null || { tail -20 "$LOG/server.log"; exit 1; }; sleep 1; done

cd "$ROBODOJO"
EVAL_NUM=$N ROBODOJO_NUM_ENVS=${ENVS:-5} ROBODOJO_RUN_ID=$TAG bash "$X/utils/setup_env_client.sh" "$X/utils" "$X/policy/$POL/deploy.yml" "$SIM_ENV" \
  "$PORT" RoboDojo "$T" arx_x5 "$POL" "ckpt_name=$TAG,action_type=joint" "$ROBODOJO" "$SEED" "$GPU" localhost 2>&1 | tee "$LOG/client.log"
