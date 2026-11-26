#!/bin/bash
# Sample the RX 9070 XT's shader clock level and busy % every 0.2 s while a stage of the given name runs.
# usage: dpm.sh <stage name> <out>
n=$1; out=$2; : > $out
until pgrep -f "stage-$n" > /dev/null || pgrep -f "y6-prof-$n" > /dev/null; do sleep 1; done
for i in $(seq 1 1500); do
  echo "$(date +%s.%N) $(grep '\*' /sys/class/drm/card1/device/pp_dpm_sclk | tr -d '\n') $(cat /sys/class/drm/card1/device/gpu_busy_percent)" >> $out
  sleep 0.2
  pgrep -f "y6-prof-$n" > /dev/null || break
done
