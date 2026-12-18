#!/bin/bash
# Kimi-K3.1-Pro EXLR8 K1.0+K3 (kindlingai, @9b96d44e, manifest k1) on Tessera v0.8.8, TP=4 on .3 .2 .5 .1 (rank order).
#   ./serve.sh start | stop | status      API: http://10.100.10.3:8100/v1  model: kimi-k3.1-pro
# Nodes: ~/kimik31/{tesserax,recipe.toml,start.sh,stop.sh,guard.sh,dropper.sh}; weights: one copy on .2 ~/models-local (.3 NFS, .5/.1 sshfs from .2).
# Env: CTX (524288; fits Q4-dense with 112.0 GiB guard, peaks 101.4-106.1 GiB / 121.6 GiB), SLOTS (1), KVTOK (=CTX), ROWS (512), HEAD_DTYPE (int4_g32), TESS_ARGS.
H=(10.100.10.3 10.100.10.2 10.100.10.5 10.100.10.1)
case "${1:-status}" in
  start) for r in 3 2 1 0; do ssh ${H[$r]} "MODEL_NAME=${MODEL_NAME:-kimi-k3.1-pro-exlr8-q4d} CTX=${CTX:-524288} SLOTS=${SLOTS:-1} KVTOK=${KVTOK:-${CTX:-524288}} ROWS=${ROWS:-512} WEIGHT_DTYPE=${WEIGHT_DTYPE:-int4_g32} HEAD_DTYPE=${HEAD_DTYPE:-int4_g32} SUM_WIRE=${SUM_WIRE:-fp8} MOE_MODE=${MOE_MODE:-tp} VERBS='${VERBS:-rocep1s0f1:3,roceP2p1s0f1:3}' TESS_ARGS='${TESS_ARGS:-}' bash ~/kimik31/start.sh $r" & done; wait ;;
  stop) for h in "${H[@]}"; do ssh $h 'bash ~/kimik31/stop.sh'; done ;;
  status) for i in 0 1 2 3; do h=${H[$i]}; echo "== rank $i $h peak $(ssh $h 'cat ~/kimik31/guard.peak 2>/dev/null') | $(ssh $h "tail -c 300 ~/kimik31/rank$i.log | tr '\r' '\n' | tail -2")"; done
          curl -s -m 5 http://10.100.10.3:8100/v1/models; echo ;;
esac
