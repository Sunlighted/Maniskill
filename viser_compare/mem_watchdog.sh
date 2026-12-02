#!/bin/bash
# Kill our training runs that exceed MAX_GB resident memory, or the largest of them when the machine has < MIN_AVAIL_GB.
MAX_GB=${MAX_GB:-40}; MIN_AVAIL_GB=${MIN_AVAIL_GB:-15}
while true; do
  ps -eo pid,rss,args | awk '$3 ~ /python$/ && $4 ~ /^train_(iter|rl|fpo|reinflow|qf3|bon|resppo|bc)\.py$/ && /--name/' | while read pid rss rest; do
    if [ $((rss / 1000000)) -ge $MAX_GB ]; then echo "$(date +%m-%d_%H:%M) kill $pid $((rss/1000000))GB ${rest##* }"; kill $pid; fi
  done
  avail=$(awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo)
  if [ $avail -lt $MIN_AVAIL_GB ]; then
    read pid rss name <<< $(ps -eo pid,rss,args --sort=-rss | awk '$3 ~ /python$/ && $4 ~ /^train_(iter|rl|fpo|reinflow|qf3|bon|resppo|bc)\.py$/ && /--name/{print $1, $2, $NF; exit}')
    [ -n "$pid" ] && echo "$(date +%m-%d_%H:%M) low memory ($avail GB): kill $pid $((rss/1000000))GB $name" && kill $pid
  fi
  sleep 30
done
