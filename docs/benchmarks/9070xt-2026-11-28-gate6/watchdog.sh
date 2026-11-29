#!/bin/bash
# g8: hang watchdog for the timed window, its own unit (runs while g8-timed is active):
#   systemd-run --user --unit g8-watchdog --collect -p MemoryMax=256M bash watchdog.sh
# Why: lab session x7ab-c4-oan (x7 binary, MTP depth 3) hung in the measured pass's S1 decode: main thread at 100 %
# CPU in user space for 40 min, every reader thread idle on a futex, GPU ~7 % busy, no log line; the stage's own
# 2400 s limit stopped it (rc 1). A hung session is a failed session either way (scorers drop rc != 0); stopping it
# after 5 silent minutes only gives the window back. Only OUR engine stages are touched (rocm-stage-{g8-,y7-ab-,x7ab-}*
# whose main process is an ntransformer binary; Strata stages never), and only when all hold:
#   the stage's .err has not grown for 300 s (the longest silent stretch of a healthy session is < 60 s: a Q8_0 P512
#   pass), and the main thread is running (state R) with its user time still rising.
# Evidence kept per hang in dumps/g8/hangs/<unit>.txt: time, the binary's sha, the last log lines, per-thread
# state / utime / stime / wchan (twice, 10 s apart), GPU busy and VRAM. Then `systemctl --user stop <unit>`.
set -u
E=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
T=/home/prodrifterdk/.hermes/workspaces/rocm-trial
O=$E/dumps/g8/hangs; mkdir -p $O
threads() {
  local p=$1 t
  for t in /proc/$p/task/*; do
    echo "$(basename $t) $(cat $t/comm 2>/dev/null) $(awk '{print $3, "utime", $14, "stime", $15}' $t/stat 2>/dev/null) wchan=$(cat $t/wchan 2>/dev/null)"
  done
}
echo "$(date '+%F %T') watchdog start"
while systemctl --user is-active -q g8-timed; do
  for u in $(systemctl --user list-units --type=service --state=active --no-legend --plain 'rocm-stage-*' | awk '{print $1}'); do
    n=${u#rocm-stage-}; n=${n%.service}
    case $n in g8-*|y7-ab-*|x7ab-*) ;; *) continue ;; esac
    p=$(systemctl --user show -p MainPID --value $u)
    [ -n "$p" ] && [ "$p" != 0 ] || continue
    case "$(cat /proc/$p/comm 2>/dev/null)" in ntransformer*) ;; *) continue ;; esac
    f=$T/stage-$n.err
    [ -f $f ] || continue
    age=$(( $(date +%s) - $(stat -c %Y $f) ))
    [ $age -ge 300 ] || continue
    s1=$(awk '{print $3, $14}' /proc/$p/stat); sleep 10; s2=$(awk '{print $3, $14}' /proc/$p/stat)
    [ "${s1%% *}" = R ] || [ "${s2%% *}" = R ] || continue
    [ "${s2#* }" -gt "${s1#* }" ] || continue
    {
      echo "$(date '+%F %T') unit $u pid $p: .err silent for ${age}s, main thread running (utime ${s1#* } -> ${s2#* } in 10 s)"
      echo "binary $(sha256sum < /proc/$p/exe | cut -c1-16) $(tr '\0' ' ' < /proc/$p/cmdline | cut -c1-600)"
      echo "--- last log lines"; tail -5 $f | cut -c1-400
      echo "--- threads (1)"; threads $p
      echo "--- gpu busy"; for i in 1 2 3 4 5; do cat /sys/class/drm/card1/device/gpu_busy_percent; sleep 1; done | tr '\n' ' '; echo
      echo "vram_used $(cat /sys/class/drm/card1/device/mem_info_vram_used)"
      echo "--- threads (2)"; threads $p
      echo "$(date '+%F %T') stopping $u"
    } > $O/$n.txt 2>&1
    systemctl --user stop $u
    echo "$(date '+%F %T') stopped $u (hang evidence $O/$n.txt)"
  done
  sleep 30
done
echo "$(date '+%F %T') watchdog end (g8-timed inactive)"
