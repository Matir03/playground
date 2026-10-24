#!/usr/bin/env python3
"""GPU watchdog for the lattice537 cycle (2026-10-12, after a host crash).

Every 30 s it reads the whole GPU through the Windows nvidia-smi.exe (WSL's
own nvidia-smi segfaults under driver 617.42), and every minute the NVIDIA
driver's Windows events. It acts on its own, logging to gpuwatch.log:

  - HOLD (no eval/sweep match chunks; chunked_match.py kills a running one
    within 5 s): VRAM >= 7400 MiB twice in a row, or GPU >= 87 C four times
    in a row (2 min), or > 20 FECS faults (nvlddmkm 13) in a minute. (The
    learner's window moved to host memory on 2026-10-13: it peaks ~3.3 GB,
    so VRAM counts during training too.) A hold
    lasts at least 30 min, then lifts once VRAM < 6500 MiB and GPU < 84 C.
  - STOP the cycle at the next generation boundary (the STOP file) and HOLD:
    any GPU reset (TDR, nvlddmkm 153), or > 100 FECS faults in a minute.
  - KILL everything on the GPU now (cycle, learner, matches): 2+ TDRs within
    30 min, or nvidia-smi failing/hanging 3 times in a row.
"""
import os, signal, subprocess, time

# The lineage's data dir (the script lives in scripts/minions/lattice537/; locks and chunk logs go with the data).
D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", "data", "models", "minions", "lattice537")
D = os.path.normpath(D)
LOG = os.path.join(D, "gpuwatch.log")
HOLD = os.path.join(D, "gpu.hold")
STOP = os.path.join(D, "STOP")
SMI = "/mnt/c/Windows/System32/nvidia-smi.exe"


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")


def sample():
    """(util %, VRAM MiB, temp C, power W) or None."""
    try:
        out = subprocess.run([SMI, "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        u, m, t, p = (x.strip() for x in out.strip().split(","))
        return int(u), int(m), int(t), float(p)
    except Exception:
        return None


def driver_events(since):
    """(FECS faults, TDRs) logged by nvlddmkm since `since` (epoch s)."""
    secs = max(int(time.time() - since), 60)
    ps = (f"$e=Get-WinEvent -FilterHashtable @{{LogName='System'; ProviderName='nvlddmkm'; "
          f"StartTime=(Get-Date).AddSeconds(-{secs})}} -ErrorAction SilentlyContinue; "
          f"'{{0}} {{1}}' -f @($e | Where-Object Id -eq 13).Count, @($e | Where-Object Id -eq 153).Count")
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True,
                             text=True, timeout=90).stdout.split()
        return int(out[0]), int(out[1])
    except Exception:
        return None


def gpu_pids():
    """Cycle shells first, then the GPU processes (matched on exact argv)."""
    shells, procs = [], []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            a = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if a[0] == b"bash" and len(a) > 1 and a[1].endswith(b"lattice537/cycle.sh"):
            shells.append(int(pid))
        elif a[0].endswith(b"minions-engine") and len(a) > 1 and a[1] in (b"lattice-gen", b"steps-match"):
            procs.append(int(pid))
        elif b"python" in a[0] and any(x.endswith((b"minions_lattice_learner.py", b"chunked_match.py", b"opt2d.py")) for x in a[1:3]):
            procs.append(int(pid))
    return shells, procs


def kill_all(why):
    open(STOP, "w").close()
    open(HOLD, "w").close()
    shells, procs = gpu_pids()
    for p in shells + procs:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass
    log(f"KILL ({why}): stopped cycle shells {shells} and GPU processes {procs}; STOP and hold set")


start = time.time()
hold_since = None
vram_hi = temp_hi = smi_fail = 0
last_ev = time.time()
tdr_times = []
log(f"gpuwatch started (pid {os.getpid()})")
while True:
    s = sample()
    if s is None:
        smi_fail += 1
        log(f"nvidia-smi failed ({smi_fail} in a row)")
        if smi_fail >= 3:
            kill_all("nvidia-smi failing")
            smi_fail = 0
    else:
        smi_fail = 0
        u, m, t, p = s
        vram_hi = vram_hi + 1 if m >= 7400 else 0
        temp_hi = temp_hi + 1 if t >= 87 else 0
        why = "VRAM %d MiB" % m if vram_hi >= 2 else "GPU %d C" % t if temp_hi >= 4 else None
        if why and not os.path.exists(HOLD):
            open(HOLD, "w").close()
            hold_since = time.time()
            log(f"HOLD ({why}; util {u}%, {p:.0f} W)")
        elif os.path.exists(HOLD) and hold_since and time.time() - hold_since > 1800 and m < 6500 and t < 84 \
                and not os.path.exists(STOP):
            os.remove(HOLD)
            hold_since = None
            log(f"hold lifted (VRAM {m} MiB, GPU {t} C)")
    if time.time() - last_ev >= 60:
        ev = driver_events(last_ev)
        last_ev = time.time()
        if ev:
            fecs, tdr = ev
            if fecs or tdr:
                log(f"driver events in the last minute: {fecs} FECS faults, {tdr} GPU resets")
            if tdr:
                tdr_times = [x for x in tdr_times if time.time() - x < 1800] + [time.time()] * tdr
                if len(tdr_times) >= 2:
                    kill_all(f"{len(tdr_times)} GPU resets within 30 min")
                elif not os.path.exists(STOP):
                    open(STOP, "w").close()
                    open(HOLD, "w").close()
                    hold_since = time.time()
                    log("GPU reset: STOP set (cycle ends at the generation boundary) and hold")
            elif fecs > 100 and not os.path.exists(STOP):
                open(STOP, "w").close()
                open(HOLD, "w").close()
                hold_since = time.time()
                log(f"{fecs} FECS faults in 1 min: STOP set and hold")
            elif fecs > 20 and not os.path.exists(HOLD):
                open(HOLD, "w").close()
                hold_since = time.time()
                log(f"{fecs} FECS faults in 1 min: hold")
    time.sleep(30)
