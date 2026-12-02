#!/bin/bash
# Compact progress of runs: status.sh <name-glob> ...   (iter:success[/zero-noise] for RL runs, round:success for iterative ones)
cd "$(dirname "$0")/rl_runs/fp/logs"
for g in "$@"; do for f in $g.log; do [ -f "$f" ] || continue
  echo "$(basename $f .log): $(grep -h " iter \| round \|Traceback\|Error" $f | awk '{for(i=1;i<=NF;i++){if($i=="iter"||$i=="round")it=$(i+1); if($i=="success")s=$(i+1); if($i=="zero-noise")z="/"$(i+1)} if($0~/Error|Traceback/) printf "ERR | "; else printf "%s:%s%s | ", it, s, z; z=""}')"
done; done
free -g | awk 'NR==2{print "RAM available", $7, "GB"}'
