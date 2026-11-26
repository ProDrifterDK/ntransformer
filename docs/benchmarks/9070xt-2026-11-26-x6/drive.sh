#!/bin/bash
# Lane x6: O_DIRECT read rate of the PC801 vs request size and depth, at IQ2_XS part sizes (516 KiB gate/up),
# random offsets in the expert region of IQ2_XS shard 1; x5's rdprobe (k adjacent parts per pread, T threads).
# Run under the GPU lock (gpu-test.sh) so no engine session reads the drive at the same time.
# usage: drive.sh <rdprobe binary>
P=$1
F=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
lo=4000000000; hi=36000000000; part=528384
for cfg in "1 8" "1 16" "1 32" "1 64" "2 16" "2 32" "3 16" "3 32" "4 16" "8 16" "1 128"; do
  set -- $cfg
  $P $F $lo $hi $part $1 $2 5
done
