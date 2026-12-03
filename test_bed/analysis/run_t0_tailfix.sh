#!/bin/sh
# power-law tail fix for every dataset/context once its zero-shot quantiles exist
cd "$(dirname "$0")/.."
L=../data/logs
for job in "rain 64" "btc 64" "rain 1024" "btc 1024" "flow 64" "flow 1024"; do
  set -- $job
  while [ ! -f results/t0_report/t0_$1_c$2_quantiles.npz ]; do sleep 30; done
  [ $1 = rain ] && while [ ! -f results/t0_report/t0_rain_fresh_c$2_quantiles.npz ]; do sleep 30; done
  python3 -m analysis.t0_tailfix --data $1 --ctx $2 --threads 2 > $L/tail_$1_c$2.log 2>&1
done
echo done > $L/tailfix.done
