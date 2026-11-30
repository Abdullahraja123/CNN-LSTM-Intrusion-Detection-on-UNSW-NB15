#!/bin/bash
# Pulls the next line from queue.txt under a lock, runs it, repeats.  Usage: ./worker.sh <id>
export UNSW_DATA=${UNSW_DATA:-data} TF_THREADS=${TF_THREADS:-1}
id=$1
while true; do
  job=$(flock queue.lock bash -c 'l=$(head -n1 queue.txt); [ -n "$l" ] && sed -i 1d queue.txt; echo "$l"')
  [ -z "$job" ] && break
  echo "=== $(date +%T) w$id $job" >> queue.log
  python3 run_dl.py $job >> train_w$id.log 2>&1 || echo "FAILED $job" >> queue.log
done
echo "=== $(date +%T) w$id DONE" >> queue.log
