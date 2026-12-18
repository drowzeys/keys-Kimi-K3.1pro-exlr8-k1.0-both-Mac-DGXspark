#!/usr/bin/env bash
# Kimi K3.1 Pro EXLR8 K1.0 (kindlingai/kimi-k3.1-pro-exlr8 main, Moonshot AI weights, Kindling/Campfire quant) on ONE Mac (TP=1),
# TensorFold native Metal engine, branch kimi-k10 (k10h: Q4 dense/shared + overlapped shared/routed + ping-pong interleaved q7x + BEAM_PASS2).
# Run from the head in a foreground ssh (macOS Local Network privacy):
#   tmux new-session -d -s kimi-k10 "ssh -tt cityhunter@192.168.6.48 bash ~/kimi-k10/serve.sh"
# Stop: kill $(cat ~/kimi-k10/serve.pid)
BIN=${BIN:-$HOME/kimi-k10/bin/tensorfold-native}
MODEL=${MODEL:-$HOME/models/kimi-k3.1-pro-exlr8-k1}
DRAFTER=${DRAFTER:-$HOME/models/Kimi-K3.1-Pro-DSpark}
CTX=${CTX:-1048576}
PORT=${PORT:-8050}
MIN_GB=${MIN_GB:-45}
CACHE=${CACHE:-8}
DFLAG="--drafter $DRAFTER"; [ "$DRAFTER" = none ] && DFLAG=""
export KIMI_DENSE_Q8=${KIMI_DENSE_Q8:-0}
export KIMI_INT8_Q4=${KIMI_INT8_Q4:-1}
export KIMI_TP1_COSTS=${KIMI_TP1_COSTS:-1}
export KIMI_BEAM_PASS2=${KIMI_BEAM_PASS2:-1}
export KIMI_BEAM_THRESH_PCT=${KIMI_BEAM_THRESH_PCT:-95}
export KIMI_VERIFY_WINDOW=${KIMI_VERIFY_WINDOW:-12}
export KIMI_SMALL_SPLIT=${KIMI_SMALL_SPLIT:-48}
cd ~/kimi-k10
$BIN serve $MODEL --host 0.0.0.0 --port $PORT --context $CTX --parallel 1 --name kimi-k3.1-pro $DFLAG --prompt-cache-gib $CACHE --keep-warm 31536000 --no-update-check $EXTRA > ~/kimi-k10/serve.log 2>&1 &
Q=$!; echo $Q > ~/kimi-k10/serve.pid
python3 ~/claude-tmp/kimi-exlr8/memguard.py --pid $Q --min-gb $MIN_GB > ~/kimi-k10/guard.log 2>&1 &
G=$!
wait $Q; RC=$?; kill $G 2>/dev/null; echo "exit $RC" >> ~/kimi-k10/serve.log; exit $RC
