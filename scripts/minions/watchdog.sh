#!/bin/bash
# Overnight watchdog (2026-10-27, user: wake up periodically so hangs are caught; pscreen.sh hung 9 h on a final
# 'wait' that also waited for its keepdisplay helper). Exits -- re-invoking the agent -- after HEARTBEAT seconds
# (default 3600) with a status line, or as soon as the GPU has been idle for IDLE_MIN minutes (default 10) while any
# queued experiment script is alive (a hang), or when no queued script is left. Run it in the background, re-arm on exit.
HEARTBEAT=${HEARTBEAT:-3600}; IDLE_MIN=${IDLE_MIN:-10}
PAT='smaps88.sh|mem87.sh|mem86.sh|t1n85.sh|t1n84.sh|t1d83.sh|t1cmp82.sh|os81.sh|slim80.sh|mem79.sh|mem78.sh|mem77.sh|mem76.sh|mem75.sh|t1curve74.sh|if73.sh|tput72.sh|tput71.sh|nw70.sh|nw69.sh|si68.sh|rt67.sh|census66.sh|tput65.sh|soak64.sh|tput63.sh|tput62.sh|tput61.sh|prof60.sh|tput58.sh|night77.sh|relax59.sh|tput57.sh|night76.sh|prof56.sh|tput56.sh|tput55.sh|night75.sh|tput54.sh|tput53.sh|tput52.sh|tput51.sh|prof50.sh|tput49.sh|soak48.sh|night73.sh|tput47.sh|exact46.sh|xdump45.sh|exact44.sh|exact43.sh|tput41.sh|tput40.sh|exact39.sh|prof38.sh|tput37.sh|tput36.sh|tput35.sh|tput34.sh|tput33.sh|tput32.sh|prof31.sh|t2curve.sh|tput30.sh|tput29.sh|tput28.sh|tput27.sh|tput26.sh|tput25.sh|tput24.sh|tput23.sh|tput22.sh|tput21.sh|tput20.sh|tput19.sh|tput18.sh|tput17.sh|tput16.sh|tput15.sh|night72.sh|night71.sh|tput14.sh|tput13.sh|night70.sh|tput12.sh|run32kq.sh|night69.sh|tput11.sh|tput10.sh|tput9.sh|tput8.sh|tput7.sh|night68.sh|night67.sh|tput6.sh|night66.sh|night65.sh|tput5.sh|night64.sh|n8narrow.sh|night63.sh|tput4.sh|night62.sh|tput2.sh|night61.sh|tput1.sh|night60.sh|night58.sh|night57.sh|night56.sh|night55.sh|night54.sh|night52.sh|night53.sh|night51.sh|night50.sh|night49.sh|night48.sh|night47.sh|night46.sh|night45.sh|night44.sh|night43.sh|night42.sh|night41.sh|night40.sh|night39.sh|night38.sh|night37.sh|night36.sh|night35.sh|night34.sh|night33.sh|night32.sh|night31.sh|night30.sh|satcap14.sh|night29.sh|night28.sh|night27.sh|night26.sh|night25.sh|night24.sh|night23.sh|night22.sh|night21.sh|night20.sh|night19b.sh|night19b.sh|night19.sh|night18.sh|night17.sh|night16.sh|night15.sh|satcap13.sh|satcap12.sh|satcap11.sh|satcap10.sh|satcap9.sh|satcap8.sh|night14.sh|satcap3.sh|night13.sh|satcap2.sh|satcap.sh|night5b.sh|night12.sh|night11.sh|night10.sh|seedchk.sh|regcheck.sh|eqwide2.sh|night7d.sh|night7c.sh|night7b.sh|night8.sh|night6d.sh|night6c.sh|eqwide.sh|night6b.sh|gpucap.sh|night7.sh|t1sweep.sh|night6.sh|night5.sh|night4.sh|night3.sh|bsn256.sh|q2.sh|poolg.sh|cand3.sh|games10.sh|cand2.sh|cand.sh|shgrid.sh|games8.sh|cgrid.sh|pkgrid.sh|esgrid.sh|etgrid.sh|games7.sh|lostdiag.sh|h2h56.sh|eval6.sh|n8energy3.sh|games5.sh|eval4.sh|eval3.sh|games2.sh|games1.sh|n8energy2.sh|depth_diag.sh|walk_c.sh|tgrid3.sh|n8night2.sh|n8energy.sh|n8night.sh|tgrid2.sh|n8trunk.sh|tgrid.sh|n8game.sh|cmatch.sh|n8gpu.sh|vresume.sh|nnmatch.sh|nqueue.sh|vnight.sh|vchain.sh|vtakegen.sh|vtake.sh|vc2.sh|vrep.sh|vinh.sh|vset.sh|vunb.sh|vtrt.sh|vspeed.sh|vkthb.sh|vkth.sh|vpol.sh|vfull.sh|t2r.sh|vnorm.sh|vord.sh|vitT.sh|vgen2.sh|vit.sh|arch.sh|vsmoke.sh|vgen.sh|t2fb2.sh|t2q.sh|t2fb.sh|ktest.sh|pscreen.sh|pick2.sh|phase.sh|xnight.sh|xnight2.sh|xchain3.sh|xchain2.sh|xchain.sh|bsn.sh|bsnw[0-9]*.sh|t2vp[0-9]*.sh|xscreen.sh|bsnw12_xy.sh|bsso_xy.sh'
start=$(date +%s); idle=0
while true; do
  alive=$(pgrep -xa "$PAT" | awk '{print $NF}' | xargs -n1 basename 2>/dev/null | tr '\n' ' ')
  util=$(nvidia-smi.exe --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r')
  if [ -z "$alive" ]; then echo "$(date +%H:%M) watchdog: no queued script alive (queue finished or died)"; exit 0; fi
  if [ "${util:-0}" -lt 3 ] && ! pgrep -x minions-engine > /dev/null && ! pgrep -f "python/minions_lattice_learner" > /dev/null && ! pgrep -f "nnue/n8train.py" > /dev/null; then
    idle=$((idle + 1))
  else
    idle=0
  fi
  if [ $idle -ge $IDLE_MIN ]; then echo "$(date +%H:%M) watchdog: GPU idle and no engine/learner for $IDLE_MIN min while alive: $alive -- possible hang"; exit 0; fi
  if [ $(( $(date +%s) - start )) -ge $HEARTBEAT ]; then echo "$(date +%H:%M) watchdog heartbeat: alive: $alive; GPU ${util}%"; exit 0; fi
  sleep 60
done
