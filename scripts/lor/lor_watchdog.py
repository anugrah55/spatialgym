"""Budget watchdog: delete Lor VMs that are DONE; delete all if total spend >= CAP. Exits when no VM runs."""
import datetime as dt, json, os, subprocess, time, uuid
L = os.path.expanduser("~/.lor/bin/lor"); CAP = 140.0
def lor(*a, t=120):
    r = subprocess.run([L, *a], capture_output=True, text=True, timeout=t); s = r.stdout
    return json.loads(s[s.find("{"):]) if "{" in s else {}
GPU_PRICE = {"H100": 3.95, "A100-80GB": 2.5, "H200": 4.54}
def rate(v):  # deleted VMs have no usd_per_hour: rebuild it from the resources
    if v.get("usd_per_hour"): return float(v["usd_per_hour"])
    r = v.get("resources", {}); g = r.get("gpu", {})
    return GPU_PRICE.get(g.get("type"), 4.54) * g.get("count", 0) + 0.02358 * r.get("cpu", 0) + 0.007992 * r.get("memory_gib", 0)
def log(*a): print(dt.datetime.now(dt.timezone.utc).strftime("%H:%M"), *a, flush=True)
empty = 0
while True:
    try:
        vms = lor("vm", "list", "--include-deleted").get("vms", [])
        now = dt.datetime.now(dt.timezone.utc); tot = 0; running = []
        for v in vms:
            s = dt.datetime.fromisoformat(v["created_at"].replace("Z", "+00:00"))
            end = v.get("deleted_at")
            e = dt.datetime.fromisoformat(end.replace("Z", "+00:00")) if end else now
            tot += (e - s).total_seconds() / 3600 * rate(v)
            if not end and v["state"] != "VM_STATE_DELETED": running.append(v)  # WAITING VMs may still bill
        log(f"spend ${tot:.2f}, running {[v['name'] for v in running]}")
        for v in running:
            done = tot >= CAP
            if not done and v["state"] != "VM_STATE_RUNNING": continue
            if not done:
                r = subprocess.run([L, "vm", "exec", "--vm-id", v["vm_id"], "--command", "test -f /root/DONE && echo DONE"],
                                   capture_output=True, text=True, timeout=120)
                done = "DONE" in r.stdout
            if done:
                log("deleting", v["name"], "(cap)" if tot >= CAP else "(done)")
                subprocess.run([L, "vm", "delete", "--vm-id", v["vm_id"]], capture_output=True, timeout=120)
        empty = empty + 1 if not running else 0
        if empty >= 5: log("no VMs for 5 checks; exiting"); break
    except Exception as ex:
        log("error", ex)
    time.sleep(180)
