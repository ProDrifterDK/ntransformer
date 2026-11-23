#!/bin/bash
# usage: sampler.sh <out.tsv> <stopfile>: every 0.5 s, epoch / RX 9070 XT VRAM used (B) /
# nvme0n1 sectors read (512 B) / MemAvailable (kB) / NVMe temp (mC), until <stopfile> exists.
out=$1; stop=$2
echo -e "# t\tvram_used\tnvme_sectors_read\tmem_avail_kb	nvme_temp_mC" > "$out"
while [ ! -e "$stop" ]; do
    v=$(cat /sys/class/drm/card1/device/mem_info_vram_used)
    s=$(awk '$3=="nvme0n1"{print $6}' /proc/diskstats)
    a=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
    c=$(cat /sys/class/nvme/nvme0/hwmon0/temp1_input)
    echo -e "$(date +%s.%N)\t$v\t$s\t$a\t$c" >> "$out"
    sleep 0.5
done
