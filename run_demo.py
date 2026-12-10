"""Run stages for the GAIFA S23 Manta Pipeline (public example)."""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
CORE = ROOT / "s23.py"

def config(path):
    with pathlib.Path(path).open(encoding="utf-8-sig") as f:
        c = json.load(f)
    rid = c["run_id"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", rid):
        raise ValueError("run_id must be unique; use 1-63 letters, digits, _ or -")
    u = urllib.parse.urlsplit(c["chat_url"])
    if (u.scheme not in ("http", "https") or not u.hostname or u.username or u.password
        or u.query or u.fragment or not u.path.endswith("/v1/chat/completions")):
        raise ValueError("chat_url must be an approved chat endpoint without embedded credentials")
    if not c["model"].strip():
        raise ValueError("set the served model name")
    c["duration_seconds"] = int(c.get("duration_seconds", 150))
    c["interval_seconds"] = float(c.get("interval_seconds", 5))
    if not 10 <= c["duration_seconds"] <= 240 or not 2 <= c["interval_seconds"] <= 30:
        raise ValueError("duration 10-240 seconds; request interval 2-30 seconds")
    return c

def cmd(step, out):
    return [sys.executable, str(CORE), step, "--out", str(out)]

def mixed(c, out):
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, NEMOTRON_CHAT_URL=c["chat_url"], NEMOTRON_MODEL=c["model"])
    opts = ["--seconds", str(c["duration_seconds"])]
    workers = []
    try:
        with (out/"inference.stdout").open("wb") as il, (out/"training.stdout").open("wb") as tl:
            workers.append(subprocess.Popen(cmd("infer",out) + opts + ["--interval",str(c["interval_seconds"])], stdout=il, stderr=subprocess.STDOUT, env=env))
            workers.append(subprocess.Popen(cmd("train",out) + opts + ["--data",str(ROOT/"data")], stdout=tl, stderr=subprocess.STDOUT))
            rs = [p.wait(timeout=c["duration_seconds"]+70) for p in workers]
        (out/"mixed-status.json").write_text(json.dumps({"inference_exit":rs[0],"training_exit":rs[1]})+"\n")
        if any(rs):
            raise RuntimeError(f"mixed workload failed (exit codes {rs}); inspect stage logs")
        print(f"Mixed stage completed, run ID: {out.name}", flush=True)
    finally:
        for p in workers:
            if p.poll() is None:
                p.terminate()
                try: p.wait(timeout=5)
                except subprocess.TimeoutExpired: p.kill(); p.wait()

def report(c, out):
    subprocess.run(cmd("report",out), check=True)
    s = json.loads((out/"summary.json").read_text())
    status = json.loads((out/"mixed-status.json").read_text())
    if any(status.values()) or not (s["overlap_observed"] and s["checkpoint_exists"] and s["inference_requests"] > 0 and s["successful_requests"] == s["inference_requests"]):
        raise RuntimeError("short-run checks did not pass; summary.json contains the observed result")
    print(f"S23 short-run checks passed: {out.name}", flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["mixed","report"])
    p.add_argument("--config",default="/s23-shared/s23-config.json")
    p.add_argument("--output-root",default="/s23-shared/s23-runs")
    a=p.parse_args()
    c=config(a.config)
    out=pathlib.Path(a.output_root)/c["run_id"]
    {"mixed":mixed,"report":report}[a.stage](c,out)

if __name__=="__main__":
    main()

