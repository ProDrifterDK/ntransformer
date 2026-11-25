#!/bin/bash
# g5: wait until MemAvailable >= <GiB> (polled every 60 s; logs once when it has to wait). Correctness sessions call
# it before they pin RAM, so a session never pins its arena into a desktop that has no room for it (the box is shared:
# a 9.94 GiB pin with 9 GiB available would push the desktop into reclaim or the OOM killer).
# usage: memwait.sh <GiB>
need_kb=$(python3 -I -c "import sys; print(int(float(sys.argv[1]) * 1048576))" "$1")
said=0
while :; do
  a=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  [ "$a" -ge "$need_kb" ] && break
  [ $said = 0 ] && { echo "$(date +%T) memwait: MemAvailable $((a / 1048576)) GiB < $1 GiB, waiting" >&2; said=1; }
  sleep 60
done
[ $said = 1 ] && echo "$(date +%T) memwait: MemAvailable $((a / 1048576)) GiB, going on" >&2
exit 0
