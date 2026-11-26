#!/bin/bash
# g5: wait until MemAvailable >= <GiB> and the device's VRAM in use (sysfs, card1 = the RX 9070 XT, before our
# session starts) <= <VRAM GB> (default 3.5), polled every 60 s; logs when it has to wait.
# Why: the box is shared. A 9.94 GiB pin with 9 GiB available pushes the desktop into reclaim or the OOM killer, and a
# desktop holding 8+ GB of VRAM (a game: 2026-11-25 16:10-16:30) cuts our tier to ~0 slots: the MTP sessions then
# fail ("batch of 20 GPU-lane experts exceeds 10 VRAM slots") and the timed numbers would not be the box's. The
# desktop's own services held 1.48-2.79 GB in Q12 and y5, so 3.5 GB only stops a heavy foreign GPU user.
# usage: memwait.sh <GiB> [<VRAM GB>]
need_kb=$(python3 -I -c "import sys; print(int(float(sys.argv[1]) * 1048576))" "$1")
vmax=$(python3 -I -c "import sys; print(int(float(sys.argv[1]) * 1e9))" "${2:-3.5}")
said=0
while :; do
  a=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  v=$(cat /sys/class/drm/card1/device/mem_info_vram_used)
  [ "$a" -ge "$need_kb" ] && [ "$v" -le "$vmax" ] && break
  [ $said = 0 ] && { echo "$(date +%T) memwait: MemAvailable $((a / 1048576)) GiB (need $1), VRAM used $((v / 1000000)) MB (max ${2:-3.5} GB), waiting" >&2; said=1; }
  sleep 60
done
[ $said = 1 ] && echo "$(date +%T) memwait: MemAvailable $((a / 1048576)) GiB, VRAM used $((v / 1000000)) MB, going on" >&2
exit 0
