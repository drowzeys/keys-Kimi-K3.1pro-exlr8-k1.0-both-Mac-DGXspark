#!/bin/bash
# Drops clean page cache every 15 s while the model loads (sshfs reads fill it; GB10 device free excludes it).
# Stops once the API on rank 0 answers /v1/models or the local rank exits.
G=~/kimik31
while sleep 15; do
  sudo -n sysctl -q -w vm.drop_caches=1 2>/dev/null
  ps -eo args | awk '$1 ~ /kimik31\/tesserax$/' | grep -q . || exit 0
  curl -s -m 3 http://10.100.10.3:8100/v1/models | grep -q kimi && { touch $G/loaded; exit 0; }
done
