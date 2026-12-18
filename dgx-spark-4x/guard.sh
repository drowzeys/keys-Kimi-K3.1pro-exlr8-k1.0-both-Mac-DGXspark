#!/bin/bash
# Kill-guard: kills tesserax if MemAvailable drops more than LIMIT GiB below the baseline taken at start.
LIMIT=${LIMIT:-104.8}; G=~/kimik31; LOG=$G/guard.log
base=$(awk '/MemAvailable/{print $2}' /proc/meminfo); peak=0
echo "$(date +%T) base $((base/1048576)) GiB limit $LIMIT" > $LOG
while sleep 1; do
  now=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  drop=$(awk -v b=$base -v n=$now 'BEGIN{printf "%.2f",(b-n)/1048576}')
  if awk -v d=$drop -v p=$peak 'BEGIN{exit !(d>p)}'; then peak=$drop; echo "$peak $(date +%T)" > $G/guard.peak; fi
  if awk -v d=$drop -v l=$LIMIT 'BEGIN{exit !(d>l)}'; then echo "$(date +%T) drop $drop > $LIMIT: killing tesserax" >> $LOG; for p in $(ps -eo pid,args | awk '$2 ~ /kimik31\/tesserax$/ {print $1}'); do kill -9 $p; done; fi
  ps -eo args | awk '$1 ~ /kimik31\/tesserax$/' | grep -q . || { [ -f $G/started ] && { echo "$(date +%T) tesserax gone, guard exits (peak $peak)" >> $LOG; exit 0; }; }
done
