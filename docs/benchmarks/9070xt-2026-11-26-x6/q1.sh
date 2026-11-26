#!/bin/bash
# Lane x6: rank-aware arena victims, untimed correctness / profile sessions (prof.sh), one binary, arms by
# Q4X_RAM_RANK_WINDOW. usage: q1.sh <binary> <tag> <window>...
D=$(dirname "$(readlink -f "$0")")
bin=$1 tag=$2; shift 2
for w in "$@"; do
  bash $D/prof.sh $tag-w$w $bin Q4X_RAM_RANK_WINDOW=$w
  [ $? = 3 ] && { echo "ABORT present: stop"; exit 3; }
done
