#!/usr/bin/env bash
# Additional experiments recommended before submission (see docs/ADDITIONAL_EXPERIMENTS.md).
#
#   STEPS="scale stress calsize eventrate msize scite_conv" bash scripts/run_additional_experiments.sh
#
# All seeds below are fresh (not among the protocol's tuning or confirmatory seeds).
# Run time on one core, roughly: scale n=8 ~1-2 min/case, n=12 several min/case (use WORKERS);
# stress/eventrate/msize ~0.5 s/case (n=4, m=30) to ~5 s/case (m=300).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
CACHE="${CACHE:-results/relation_conformal/cache}"
RES="${RES:-results/relation_conformal}"
WORKERS="${WORKERS:-7}"
SCITE_BIN="${SCITE_BIN:-third_party/SCITE/scite}"
STEPS="${STEPS:-scale stress calsize eventrate msize scite_conv}"
has() { [[ " $STEPS " == *" $1 "* ]]; }
MIX4=$CACHE/final_n4_m30_mix10/evidence_cache.npz

# E1 (P0) scale: truth-free SCITE pools for n = 8 and 12; calibration on a mixture, tests on mixture,
# no-event and single-event environments built with the same pool construction.
if has scale; then
  for n in 8 12; do
    MEC=128; [ $n -ge 12 ] && MEC=512
    P="python scripts/build_pool_cache.py --n $n --m 100 --scite-bin $SCITE_BIN --scite-loops 20000 --sample-every 20 \
       --map-neighbors --max-event-configs $MEC --workers $WORKERS"
    $P --cases 600 --environment mixture --event-prob 0.10 --seed 3710$n --out-dir $RES/pool/n${n}_m100_mix10
    $P --cases 400 --environment isa --seed 3720$n --out-dir $RES/pool/n${n}_m100_isa
    $P --cases 400 --environment dollo1 --seed 3730$n --out-dir $RES/pool/n${n}_m100_dollo1
    $P --cases 400 --environment parallel1 --seed 3740$n --out-dir $RES/pool/n${n}_m100_parallel1
    python scripts/relation_pool_eval.py --cal mix10=$RES/pool/n${n}_m100_mix10/pool_cache.npz \
      --test mix10=$RES/pool/n${n}_m100_mix10/pool_cache.npz --test isa=$RES/pool/n${n}_m100_isa/pool_cache.npz \
      --test dollo1=$RES/pool/n${n}_m100_dollo1/pool_cache.npz --test parallel1=$RES/pool/n${n}_m100_parallel1/pool_cache.npz \
      --top-k 2,5,10,20,50,full --out-dir $RES/pool_eval/n${n}
  done
fi

# E3 (P1) misspecification beyond single events, frozen thresholds from the confirmatory n=4 mixture.
if has stress; then
  S="python scripts/build_stress_cache.py --n 4 --m 30 --cases 600 --environment mixture --event-prob 0.10 --workers $WORKERS"
  $S --seed 37501 --heterogeneous-noise 0.5 --out-dir $CACHE/stress_n4_hetnoise05
  $S --seed 37502 --heterogeneous-noise 1.0 --out-dir $CACHE/stress_n4_hetnoise10
  $S --seed 37503 --doublet-rate 0.05 --out-dir $CACHE/stress_n4_doublet05
  $S --seed 37504 --doublet-rate 0.10 --out-dir $CACHE/stress_n4_doublet10
  $S --seed 37505 --locus-dropout 0.3 --out-dir $CACHE/stress_n4_locusdrop03
  $S --seed 37506 --beta-obs 0.30 --out-dir $CACHE/stress_n4_beta030
  $S --seed 37507 --missing 0.20 --out-dir $CACHE/stress_n4_missing020
  T=""
  for s in hetnoise05 hetnoise10 doublet05 doublet10 locusdrop03 beta030 missing020; do
    T="$T --test $s=$CACHE/stress_n4_$s/evidence_cache.npz"
  done
  python scripts/relation_event_stratified_eval.py --protocol protocol/relation_final_protocol.json \
    --cal mix10=$MIX4 --test mix10=$MIX4 $T --out-dir $RES/stress/n4
fi

# E4 (P1) calibration size and alpha (marginal validity and split-to-split variability).
if has calsize; then
  for N in 50 100 500; do
    python scripts/relation_variant_eval.py --cal mix10=$MIX4 --lambdas 6 --top-k 2,5,10,full --rules floor4 \
      --calibration-cases $N --test-cases 400 --reps 200 --seed 20261101 --out-dir $RES/calsize/n4_N$N
  done
  for A in 0.05 0.20; do
    python scripts/relation_variant_eval.py --cal mix10=$MIX4 --lambdas 6 --top-k 2,5,10,full --rules floor4 \
      --alpha $A --calibration-cases 200 --test-cases 400 --reps 200 --seed 20261101 --out-dir $RES/calsize/n4_alpha$A
  done
fi

# E7 (P2) event-rate sweep with fresh, larger caches (binomial CIs from the cache size).
if has eventrate; then
  B="python scripts/build_relation_evidence_cache.py --n 4 --m 30 --cases 1000 --environment mixture --workers $WORKERS"
  $B --event-prob 0.05 --seed 37605 --out-dir $CACHE/eventrate_n4_mix05
  $B --event-prob 0.20 --seed 37620 --out-dir $CACHE/eventrate_n4_mix20
  $B --event-prob 0.30 --seed 37630 --out-dir $CACHE/eventrate_n4_mix30
  python scripts/relation_event_stratified_eval.py --protocol protocol/relation_final_protocol.json --cal mix10=$MIX4 \
    --test mix10=$MIX4 --test mix05=$CACHE/eventrate_n4_mix05/evidence_cache.npz \
    --test mix20=$CACHE/eventrate_n4_mix20/evidence_cache.npz --test mix30=$CACHE/eventrate_n4_mix30/evidence_cache.npz \
    --out-dir $RES/eventrate/n4
fi

# E8 (P2) number of cells: resolution and validity for m = 100 and 300 at n = 4 (own calibration per m).
if has msize; then
  for m in 100 300; do
    python scripts/build_relation_evidence_cache.py --n 4 --m $m --cases 1000 --environment mixture --event-prob 0.10 \
      --seed 3770$m --workers $WORKERS --out-dir $CACHE/msize_n4_m${m}_mix10
    python scripts/relation_variant_eval.py --cal mix10=$CACHE/msize_n4_m${m}_mix10/evidence_cache.npz --lambdas 6 \
      --top-k 2,5,10,20,50,full --rules floor4,abstain,unanimity --calibration-cases 200 --test-cases 400 --reps 200 \
      --seed 20261101 --out-dir $RES/msize/n4_m$m
  done
fi

# E6 (P2) SCITE chain length: 20,000 versus 200,000 steps on the n=5 mixture cache.
if has scite_conv; then
  python scripts/run_scite_on_cache.py --cache $CACHE/final_n5_m100_mix10/evidence_cache.npz --scite-bin $SCITE_BIN \
    --loops 200000 --sample-every 200 --workers $WORKERS --out-dir $RES/scite/final_n5_m100_mix10_long
  python scripts/relation_baselines.py --cache $CACHE/final_n5_m100_mix10/evidence_cache.npz \
    --scite-dir $RES/scite/final_n5_m100_mix10_long --seed 20261023 --out-dir $RES/baselines/n5_mix10_scite_long
fi
echo "ADDITIONAL_EXPERIMENTS_OK (steps: $STEPS)"
