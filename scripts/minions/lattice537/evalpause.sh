#!/bin/bash
# While a learner (minions_lattice_learner.py) runs, pause (SIGSTOP) every
# steps-match process -- the cycle's detached evals and side experiments --
# and resume (SIGCONT) them after. Beside an 800-visit eval match the learner
# ran at ~160 s/step; with the match paused it finished 46 steps in < 60 s
# (2026-10-12 10:21). Pausing costs the evals only the training's minutes.
D=/home/matir/playground/data/models/minions/lattice537
LOG=$D/evalpause.log
paused=""
resume() { for p in $paused; do kill -CONT $p 2>/dev/null; done; [ -n "$paused" ] && echo "$(date +%T) resumed $paused" >> $LOG; paused=""; }
trap 'resume; exit 0' TERM INT
while true; do
  if ps -eo args | grep -q "[m]inions_lattice_learner"; then
    for p in $(ps -eo pid,args | awk '/minions-engine steps-match/ && !/awk/ {print $1}'); do
      case " $paused " in *" $p "*) ;; *) kill -STOP $p 2>/dev/null && paused="$paused $p" && echo "$(date +%T) paused $p" >> $LOG ;; esac
    done
  else
    resume
  fi
  sleep 5
done
