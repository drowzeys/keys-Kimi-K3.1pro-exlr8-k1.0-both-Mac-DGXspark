#!/bin/bash
# start.sh RANK : pick the weights path, write recipe, start guard + cache dropper + one tesserax rank.
set -u
R=$1; CTX=${CTX:-524288}; SLOTS=${SLOTS:-2}; KVTOK=${KVTOK:-$CTX}; ROWS=${ROWS:-2048}; HEAD_DTYPE=${HEAD_DTYPE:-int4_g32}; WEIGHT_DTYPE=${WEIGHT_DTYPE:-int4_g32}; SUM_WIRE=${SUM_WIRE:-fp8}; MOE_MODE=${MOE_MODE:-tp}; MODEL_NAME=${MODEL_NAME:-kimi-k3.1-pro-exlr8-q4d}
G=~/kimik31; mkdir -p $G/recipe-run $G/m2
# Weights: one copy on .2 NVMe. .2 reads it locally, .3 over its NFS mount, .5/.1 over sshfs from .2.
if [ -d ~/models-local/$MODEL_NAME/experts ]; then M=~/models-local/$MODEL_NAME
elif [ -d /mnt/spark2-models-local/$MODEL_NAME/experts ]; then M=/mnt/spark2-models-local/$MODEL_NAME
else SSHFS=$(command -v sshfs || echo ~/bin/sshfs)
  mountpoint -q $G/m2 || $SSHFS keyspark@10.100.10.2:/home/keyspark/models-local $G/m2 -o ro,reconnect,ServerAliveInterval=15,max_conns=8,Ciphers=aes128-gcm@openssh.com,kernel_cache || { echo "sshfs mount failed"; exit 1; }
  M=$G/m2/$MODEL_NAME; fi
M=${MODEL_DIR:-$M}
D=${DRAFT_DIR:-$(dirname "$M")/Kimi-K3.1-Pro-DSpark}
sed -e "s|MODEL_DIR|$M|" -e "s|DRAFT_DIR|$D|" -e "s|WEIGHT_DTYPE|$WEIGHT_DTYPE|" -e "s|HEAD_DTYPE|$HEAD_DTYPE|" -e "s|SUM_WIRE|$SUM_WIRE|" -e "s|MOE_MODE|$MOE_MODE|" -e "s|= CTX|= $CTX|" -e "s|SLOTS|$SLOTS|" -e "s|KVTOK|$KVTOK|" -e "s|ROWS|$ROWS|" $G/recipe.toml > $G/recipe-run/recipe.toml
PEERS=10.100.10.3:29510,10.100.10.2:29510,10.100.10.5:29510,10.100.10.1:29510
EXTRA=""; [ "$R" = 0 ] && EXTRA="--host 0.0.0.0 --port 8100"
sudo -n sysctl -q -w vm.drop_caches=1 2>/dev/null; sleep 2
rm -f $G/started $G/loaded; nohup $G/guard.sh > /dev/null 2>&1 &
nohup $G/dropper.sh > /dev/null 2>&1 &
nohup $G/tesserax --recipe $G/recipe-run serve --rank $R --peers $PEERS --verbs ${VERBS:-rocep1s0f1:3,roceP2p1s0f1:3} $EXTRA ${TESS_ARGS:-} > $G/rank$R.log 2>&1 &
echo $! > $G/tess.pid; sleep 2; touch $G/started
echo "rank $R pid $(cat $G/tess.pid) ctx $CTX slots $SLOTS kv $KVTOK rows $ROWS wd $WEIGHT_DTYPE head $HEAD_DTYPE wire $SUM_WIRE moe $MOE_MODE draft $D"
