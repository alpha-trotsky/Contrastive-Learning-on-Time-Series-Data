#!/bin/sh
# t0 zero-shot and embeddings (3 threads); flow jobs wait for the flow cache.
cd "$(dirname "$0")/.."
L=../data/logs
for c in 64 1024; do
  for d in rain btc rain_fresh; do
    [ -f results/t0_report/t0_${d}_c${c}.json ] || python3 -m analysis.t0_zero_shot --data $d --ctx $c --threads 3 > $L/zs_${d}_c${c}.log 2>&1
  done
done
while [ ! -f ../data/flow.npz ]; do sleep 30; done
for c in 64 1024; do
  [ -f results/t0_report/t0_flow_c${c}.json ] || python3 -m analysis.t0_zero_shot --data flow --ctx $c --threads 3 > $L/zs_flow_c${c}.log 2>&1
done
for c in 64 1024; do
  for d in rain_fresh rain btc flow; do
    python3 -m analysis.t0_embed --data $d --ctx $c --threads 3 > $L/emb_${d}_c${c}.log 2>&1
  done
done
echo done > $L/queue_a.done
