#!/usr/bin/env bash
BIN=${BIN:-$HOME/kimi-k10/bin/tensorfold-native.k10o3}
MODEL=${MODEL:-$HOME/models/kimi-k3.1-pro-exlr8-k1}
DRAFTER=${DRAFTER:-$HOME/models/Kimi-K3.1-Pro-DSpark}
SPEEDUP=${SPEEDUP:-$HOME/kimi-k10/rank0-kimi-k10.json}
CTX=${CTX:-1048576}
PORT=${PORT:-8050}
MIN_GB=${MIN_GB:-45}
CACHE=${CACHE:-8}
export KIMI_SLICE_HALVES=${KIMI_SLICE_HALVES:-0:16}
export KIMI_DENSE_Q8=${KIMI_DENSE_Q8:-0}
export KIMI_INT8_Q4=${KIMI_INT8_Q4:-1}
export KIMI_DENSE_MMA_MIN=${KIMI_DENSE_MMA_MIN:-1}
export KIMI_RPF=${KIMI_RPF:-3}
export KIMI_DENSE_WIDE=${KIMI_DENSE_WIDE:-1}
export KIMI_PREFILL_ROWS=${KIMI_PREFILL_ROWS:-4096}
export KIMI_PIPE=${KIMI_PIPE:-1}
export KIMI_WIRE16=${KIMI_WIRE16:-1}
export KIMI_MLA_T=${KIMI_MLA_T:-1}
export KIMI_TREE=${KIMI_TREE:-0}
export KIMI_WINDOW_COSTS=${KIMI_WINDOW_COSTS:-76,77,88,99,112,126,138,152}
export KIMI_PAIR_COMPACT=${KIMI_PAIR_COMPACT:-0}
cd ~/kimi-k10
$BIN serve $MODEL --speed-up $SPEEDUP --host 0.0.0.0 --port $PORT --context $CTX --parallel 1 --name kimi-k3.1-pro --drafter $DRAFTER --prompt-cache-gib $CACHE --keep-warm 31536000 --no-update-check $EXTRA > ~/kimi-k10/serve_r0.log 2>&1 &
Q=$!; echo $Q > ~/kimi-k10/serve.pid
python3 ~/claude-tmp/kimi-exlr8/memguard.py --pid $Q --min-gb $MIN_GB > ~/kimi-k10/guard_r0.log 2>&1 &
G=$!
wait $Q; RC=$?; kill $G 2>/dev/null; echo "exit $RC" >> ~/kimi-k10/serve_r0.log; exit $RC
