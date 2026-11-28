"""
Read-only bot supervisor. Never connects to the exchange, never touches the bot.
It only reads:
  * the bot's log file                         (takes, markouts, stop-outs, errors, restarts)
  * research/data/status_*_<tag>.csv           (total PnL + positions, written by the bot)
  * the process list                           (is the bot running?)

Run:   /opt/venv/bin/python /home/workspace/your_optiver_workspace/research/watch_bot.py
       optional: --log /path/to/bot.log --tag 1540 --proc mm_bot_15_40 --every 5
Stop:  Ctrl+C
"""

import argparse
import csv
import glob
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# alert thresholds
STALE_S = 15            # status file not updated for this long -> bot probably stuck/disconnected
POS_ALERT = 20          # |position| in one stock above this
NET_ALERT = 40          # |net position| above this
DROP_5M = 50            # PnL fell more than this within 5 minutes
LOOKBACK_MIN = 30       # stats window for takes / markouts


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default="/home/workspace/mm_bot_15_40.log")
    p.add_argument("--tag", default="1540")
    p.add_argument("--proc", default="mm_bot_15_40")
    p.add_argument("--every", type=float, default=5.0)
    return p.parse_args()


def utcnow():
    return datetime.now(timezone.utc)


def proc_running(name):
    try:
        out = subprocess.run(["pgrep", "-af", name], capture_output=True, text=True).stdout
    except Exception:
        return None
    lines = [l for l in out.splitlines() if "python" in l and "watch_bot" not in l and "pgrep" not in l]
    return lines


def read_status(tag, minutes=30):
    """All status rows of the bot's recent files: [(time, pnl, positions)]."""
    rows = []
    cutoff = time.time() - minutes * 60
    for path in sorted(glob.glob(os.path.join(DATA_DIR, f"status_*_{tag}.csv"))):
        if os.path.getmtime(path) < cutoff:
            continue
        try:
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    try:
                        t = datetime.fromisoformat(r["recv_ts"])
                        rows.append((t, float(r["pnl"]), json.loads(r["positions_json"])))
                    except (ValueError, KeyError, TypeError):
                        continue
        except OSError:
            continue
    rows.sort(key=lambda x: x[0])
    return rows


LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ (\w+) (.*)$")


def read_log(path, minutes):
    """Recent log events (UTC timestamps as written by the bot's logging)."""
    ev = {"take": [], "markout": [], "stopout": [], "warn": [], "error": [], "starts": [], "pnl_line": None,
          "mode": None}
    if not os.path.exists(path):
        return ev
    cutoff = utcnow().replace(tzinfo=None).timestamp() - minutes * 60
    with open(path, errors="replace") as f:
        for line in f:
            m = LINE.match(line)
            if not m:
                continue
            ts = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S")
            if ts.timestamp() < cutoff:
                continue
            level, msg = m[2], m[3]
            hhmmss = m[1][11:]
            if msg.startswith("TAKE "):
                ev["take"].append((hhmmss, msg))
            elif msg.startswith("MARKOUT "):
                mk = re.search(r"([+-]?\d+\.\d+) ticks/lot", msg)
                if mk:
                    ev["markout"].append((hhmmss, msg.split()[1], float(mk[1])))
            elif "STOP-OUT" in msg:
                ev["stopout"].append((hhmmss, msg))
            elif msg.startswith("calibration on") or msg.startswith("Trading"):
                ev["starts"].append(hhmmss)
            elif msg.startswith("PnL session"):
                ev["pnl_line"] = (hhmmss, msg)
                mm = re.search(r"mode (\w+)", msg)
                ev["mode"] = mm[1] if mm else None
            if level == "ERROR":
                ev["error"].append((hhmmss, msg))
            elif level == "WARNING" and "STOP-OUT" not in msg and "Disconnected from" not in msg \
                    and "Client disconnected" not in msg:
                ev["warn"].append((hhmmss, msg))
    return ev


def render(args):
    alerts = []
    now = utcnow()
    procs = proc_running(args.proc)
    status = read_status(args.tag)
    ev = read_log(args.log, LOOKBACK_MIN)

    os.system("clear")
    print(f"BOT WATCH (read-only)  {now:%H:%M:%S} UTC   log: {args.log}\n")

    # process
    if procs is None:
        print("process : (pgrep unavailable)")
    elif procs:
        print(f"process : RUNNING  ({len(procs)}x)  {procs[0][:90]}")
        if len(procs) > 1:
            alerts.append("more than one bot process running -> they will kick each other")
    else:
        print("process : NOT RUNNING")
        alerts.append("bot process not found")

    # PnL / positions from the bot's status file
    if status:
        t, pnl, pos = status[-1]
        age = (now - t).total_seconds()
        held = {k: v for k, v in pos.items() if v}
        net = sum(pos.values())
        old = [p for tt, p, _ in status if (t - tt).total_seconds() >= 300]
        d5 = pnl - old[-1] if old else None
        d15 = [p for tt, p, _ in status if (t - tt).total_seconds() >= 900]
        print(f"PnL     : {pnl:+.1f}   5m {('%+.1f' % d5) if d5 is not None else '-'}   "
              f"15m {('%+.1f' % (pnl - d15[-1])) if d15 else '-'}   (status {age:.0f}s old)")
        print(f"position: {' '.join(f'{k}:{v:+d}' for k, v in sorted(held.items())) or 'flat'}   net {net:+d}")
        if age > STALE_S:
            alerts.append(f"status not updated for {age:.0f}s (bot stuck or disconnected?)")
        for k, v in held.items():
            if abs(v) > POS_ALERT:
                alerts.append(f"{k} position {v:+d} > {POS_ALERT}")
        if abs(net) > NET_ALERT:
            alerts.append(f"net position {net:+d}")
        if d5 is not None and d5 < -DROP_5M:
            alerts.append(f"PnL dropped {d5:.1f} in 5 min")
    else:
        print("PnL     : no status file found yet")

    if ev["pnl_line"]:
        print(f"bot     : [{ev['pnl_line'][0]}] {ev['pnl_line'][1][:150]}")
    if ev["mode"] and ev["mode"] != "normal":
        alerts.append(f"bot risk mode = {ev['mode']}")

    # activity over the lookback window
    print(f"\nlast {LOOKBACK_MIN} min: restarts {max(0, len(ev['starts']) - 1)}   takes {len(ev['take'])}   "
          f"stop-outs {len(ev['stopout'])}   warnings {len(ev['warn'])}   errors {len(ev['error'])}")
    if len(ev["starts"]) > 3:
        alerts.append(f"{len(ev['starts'])} (re)starts in {LOOKBACK_MIN} min -> stop restarting, let it run")

    by = {}
    for _, iid, mk in ev["markout"]:
        by.setdefault(iid, []).append(mk)
    if by:
        print("markout (ticks/lot 5s after each take, + = good):")
        for iid, v in sorted(by.items()):
            print(f"   {iid:5} n={len(v):3}  mean {sum(v) / len(v):+5.2f}   last5 {' '.join(f'{x:+.1f}' for x in v[-5:])}")
            if len(v) >= 6 and sum(v[-6:]) / 6 < -1.0:
                alerts.append(f"{iid} takes losing (last 6 mean {sum(v[-6:]) / 6:+.2f})")
    print("\nrecent events:")
    recent = sorted(
        [(t, "TAKE", m[:110]) for t, m in ev["take"][-5:]]
        + [(t, "STOP", m[:110]) for t, m in ev["stopout"][-3:]]
        + [(t, "WARN", m[:110]) for t, m in ev["warn"][-3:]]
        + [(t, "ERR ", m[:110]) for t, m in ev["error"][-3:]]
    )[-10:]
    for t, kind, m in recent:
        print(f"   {t} {kind} {m}")
    if not recent:
        print("   none (the strategy only trades when a leader jumps; quiet periods are normal)")

    print("\nALERTS:" if alerts else "\nALERTS: none")
    for a in alerts:
        print(f"   !! {a}")


def main():
    args = parse_args()
    while True:
        try:
            render(args)
        except Exception as e:     # a watcher must never die on a half-written line
            print(f"watch error: {e}")
        time.sleep(args.every)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
