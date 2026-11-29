#!/usr/bin/env python3
"""
run_all.py - runs the WHOLE three-policy experiment unattended (e.g. overnight), then evaluates and reports.

  python run_all.py                       # everything: 2 conditions x 3 seeds x 3 stages + baselines
  python run_all.py --dry-run             # only print what it would do
  python run_all.py --seeds 1 --iters 60  # a quicker first pass
  python run_all.py --no-baselines        # only the three-policy pipeline

RESUMABLE: every step checks for its output first (policy / start pool / chain result / evaluation) and is
skipped if it is already there - after a crash, a reboot or Ctrl+C just run the same command again. Training
also saves a checkpoint every 5 iterations, so a training step stopped half-way continues where it stopped
(e.g. run it only at night: stop it in the morning, start the same command in the evening).
A failing step is logged and the rest continues. Everything is logged to run_all.log.

Order per condition (fixed / random) and seed, in the planned hand's action space (design):
  reach -> start pool after reach -> handle (from that pool) -> pool after handle -> door (from it) -> chain
  (every stage learns from scratch by default; --bc-stages reach door starts those two from cloning)
  python run_all.py --runs-dir runs_v4 --no-baselines   # a new run beside the old one, Q1 only
  (v4 default: the skills ON - a real grasp on the handle, the hand not the forearm on the door - and all three
   stages cloned from the hand-written controller, then fine-tuned)
then the baselines - Q2a: handle with synergy vs every-joint actions, both FROM SCRATCH (the DOF effect on
learning); Q2b: one policy for the whole sequence - then evaluation of every run, and the report.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


SWEEP_MODES = ("full", "design", "linked", "fingers", "synergy", "gripper")   # most -> fewest finger motors
PAUSED = 75                                   # exit code of a training step that stopped on purpose (checkpoint)
LOCK, STOPFILE = os.path.join(HERE, "run_all.lock"), os.path.join(HERE, "STOP")


class StopRun(Exception):
    pass


def pid_alive(pid):
    """Is that process still running? (Windows: never use os.kill here - it would KILL the process.)"""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)              # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259              # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def read_lock():
    try:
        pid, started = open(LOCK).read().split("|", 1)
        return int(pid), started.strip()
    except Exception:
        return None


def keep_awake(on):
    """While the run is going, Windows must not go to sleep (released again at the end)."""
    if os.name != "nt":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:
        pass


def next_time(hhmm):
    """epoch seconds of the next HH:MM (today or tomorrow)"""
    h, m = (int(x) for x in hhmm.split(":"))
    now = time.localtime()
    t = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, h, m, 0, 0, 0, -1))
    return t if t > time.time() else t + 86400


def status(a):
    """Progress from the run's files and log: what is done, what runs now, how long the rest takes."""
    import re
    R = a.runs_dir.rstrip("/\\")
    lk = read_lock()
    state = (f"RUNNING (pid {lk[0]}, started {lk[1]})" if lk and pid_alive(lk[0]) else "NOT running")
    if os.path.exists(STOPFILE):
        state += " - a stop is requested (it stops at the next checkpoint)"
    tag = lambda t: "" if t in a.bc_stages else "_scratch"
    kinds, todo, done_n = [], [], 0
    for cond in a.conditions:
        for sd in a.seed_list:
            tg = f"{cond}_s{sd}"
            run = {t: f"{R}/{t}_ars_{cond}_{a.mode}{tag(t)}_s{sd}" for t in ("reach", "handle", "door")}
            items = [("train reach", run["reach"] + "/DONE"), ("pool", f"{R}/starts/after_reach_{a.mode}_{tg}.pkl"),
                     ("train handle", run["handle"] + "/DONE"), ("pool", f"{R}/starts/after_handle_{a.mode}_{tg}.pkl"),
                     ("train door", run["door"] + "/DONE"), ("chain", f"{R}/chain_ars_{tg}/chain_eval.csv")]
            for k, out in items:
                kinds.append(k)
                if os.path.exists(os.path.join(HERE, out)):
                    done_n += 1
                else:
                    todo.append((tg, k))
    # typical minutes per kind of step, from this run's log
    dur, cur, it_now, it_max = {}, None, None, None
    log_path = os.path.join(HERE, "run_all.log")
    lines = open(log_path, errors="ignore").read().splitlines() if os.path.exists(log_path) else []
    for ln in lines:
        m = re.search(r"\] done  \S+: (train reach|train handle|train door|pool after \w+|chain).*\(([\d.]+) min\)", ln)
        if m:
            k = "pool" if m.group(1).startswith("pool") else m.group(1).split(" (")[0]
            dur.setdefault(k, []).append(float(m.group(2)))
        m = re.search(r"\] start (\S+: .+)$", ln)
        if m:
            cur, it_now = m.group(1), None
        m = re.search(r"\[ars\] it +(\d+)", ln) or re.search(r"checkpoint at iteration (\d+) of (\d+)", ln)
        if m:
            it_now = int(m.group(1))
    default = {"train reach": 10, "train handle": 120, "train door": 40, "pool": 5, "chain": 8}
    avg = {k: (sum(v) / len(v) if v else default[k]) for k, v in ((k, dur.get(k, [])) for k in default)}
    remaining = sum(avg[k] for _, k in todo)
    if cur and it_now and ("train handle" in cur or "train reach" in cur or "train door" in cur):
        it_max = a.handle_iters if "handle" in cur else a.iters
        k = "train handle" if "handle" in cur else "train reach" if "reach" in cur else "train door"
        remaining -= avg[k] * min(it_now / it_max, 1.0)
    print(f"run_all status ({R}): {state}")
    print(f"  pipeline steps finished: {done_n} of {len(kinds)}  (then: evaluation of every run + report)")
    if cur:
        print(f"  last started: {cur}" + (f"  - iteration {it_now} of {it_max} ({it_now / it_max * 100:.0f} %)"
                                          if it_max else ""))
    print(f"  estimated computing time left: {max(remaining, 0) / 60:.1f} h  (+ ~{len(todo) and 1 or 0} h evaluation)"
          f"  = about {max(remaining, 0) / 60 / 10:.1f} nights of 10 h")
    nxt = [f"{tg}: {k}" for tg, k in todo[:3]]
    if nxt:
        print(f"  next: {', '.join(nxt)}{' ...' if len(todo) > 3 else ''}")


class Runner:
    def __init__(self, a):
        self.a = a
        self.log_f = open(os.path.join(HERE, "run_all.log"), "a")
        self.done, self.skipped, self.failed = 0, 0, []
        self.t0 = time.time()

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.log_f.write(line + "\n")
        self.log_f.flush()

    def step(self, name, args, output, force=False):
        """Run `experiment.py args` unless `output` exists. A training step counts as done only when its DONE
        marker exists (written after the LAST iteration) - a run cut off half-way is trained again from the start.
        Runs from before DONE existed count as done if their progress.csv reached the final iteration."""
        if output and output.endswith("/DONE") and not os.path.exists(os.path.join(HERE, output)):
            prog = os.path.join(HERE, os.path.dirname(output), "progress.csv")
            want = args[args.index("--iters") + 1] if "--iters" in args else None
            if want and os.path.exists(prog):
                rows = [l.split(",")[0] for l in open(prog).read().splitlines()[1:] if l.strip()]
                if rows and rows[-1] == want:
                    open(os.path.join(HERE, output), "w").write("finished (older run, from progress.csv)\n")
        if output and os.path.exists(os.path.join(HERE, output)) and not force:
            self.skipped += 1
            self.log(f"skip  {name}  (already done: {output})")
            return "skipped"
        if force and output and output.endswith("/DONE"):          # out of date: no resuming from its checkpoint
            ck = os.path.join(HERE, os.path.dirname(output), "checkpoint.npz")
            if os.path.exists(ck):
                os.remove(ck)
        if force and output and os.path.exists(os.path.join(HERE, output)):
            self.log(f"redo  {name}  (an earlier step of this seed was redone, so this one is out of date)")
            if output.endswith("/DONE"):
                os.remove(os.path.join(HERE, output))
        if "--workers" in args:                                    # use the (possibly reduced) worker count
            args = list(args)
            args[args.index("--workers") + 1] = str(self.a.workers)
        if os.path.exists(STOPFILE) or (self.a.stop_at and time.time() >= self.a.stop_at):
            raise StopRun("stop requested" if os.path.exists(STOPFILE) else "stop time reached")
        uses_models = args[0] in ("train", "starts")              # the others read paths from the runs
        cmd = [sys.executable, os.path.join(HERE, "experiment.py")] + args + (self.a.model_args if uses_models else [])
        self.log(f"start {name}")
        if self.a.dry_run:
            self.log("      " + " ".join(cmd))
            return "ran"
        t = time.time()
        while True:
            log_path = os.path.join(HERE, "run_all.log")
            start = os.path.getsize(log_path) if os.path.exists(log_path) else 0
            with open(log_path, "a") as out:
                res = subprocess.run(cmd, cwd=HERE, stdout=out, stderr=subprocess.STDOUT)
            if res.returncode == PAUSED:                           # stopped on purpose at a checkpoint
                raise StopRun(f"{name} paused at a checkpoint")
            if res.returncode == 0 and (not output or os.path.exists(os.path.join(HERE, output))):
                self.done += 1
                self.log(f"done  {name}  ({(time.time() - t) / 60:.1f} min)")
                return "ran"
            # out of memory (every worker holds a copy of the simulation): retry with half the workers
            with open(log_path, errors="ignore") as f:
                f.seek(start)
                tail = f.read()
            oom = ("allocate memory" in tail or "MemoryError" in tail or "paging file" in tail.lower()
                   or "rollouts timed out" in tail)                # a hang = a dead worker, usually memory
            if oom and "--workers" in cmd:
                k = cmd.index("--workers") + 1
                w = int(cmd[k])
                if w > 2:
                    cmd[k] = str(max(2, w // 2))
                    self.a.workers = int(cmd[k])                 # and for every later step
                    self.log(f"      out of memory with {w} workers - retrying {name} with {cmd[k]}")
                    continue
            break
        self.failed.append(name)
        self.log(f"FAIL  {name}  (exit {res.returncode}) - see run_all.log; continuing")
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only-seeds", nargs="+", type=int, default=None, metavar="N",
                    help="run just these seed numbers (e.g. one seed per computer: --only-seeds 0 on the first, "
                         "--only-seeds 1 on the second; copy the run folders together, then report)")
    ap.add_argument("--conditions", nargs="+", default=["fixed", "random"], choices=["fixed", "random"])
    ap.add_argument("--mode", choices=list(SWEEP_MODES), default="design",
                    help="action space of the pipeline (default design = the planned hand)")
    ap.add_argument("--sweep", nargs="*", default=None, metavar="MODE",
                    help="actuation sweep: train the HANDLE stage with each of these finger-motor schemes on "
                         "randomized doors and test it on the unseen doors. '--sweep' alone = all six: full 16 "
                         "motors, design 10, linked 7, fingers 6, synergy 4, gripper 2")
    ap.add_argument("--sweep-init", choices=["clone", "scratch", "both"], default="clone",
                    help="sweep runs start from the hand-written grip (clone, default), from nothing (scratch), or both")
    ap.add_argument("--no-grasp-rule", action="store_true",
                    help="turn ONLY the grasp rule off (for the grasp rule x randomization comparison; use another "
                         "--runs-dir)")
    ap.add_argument("--iters", type=int, default=150, help="ARS iterations for reach / door (default 150)")
    ap.add_argument("--handle-iters", type=int, default=300,
                    help="ARS iterations for handle, full, and door when it learns from scratch (default 300)")
    ap.add_argument("--bc-stages", nargs="*", default=["reach", "handle", "door"],
                    help="stages started from behaviour cloning, then fine-tuned by ARS (default: all three - with the "
                         "v4 grasp rule a wrapping grasp is hard to find by chance; the hand-written 'wrap' controller "
                         "demonstrates it). '--bc-stages' with nothing after it = everything from scratch (v3)")
    ap.add_argument("--no-skills", action="store_true",
                    help="v1-v3 rules: no grasp needed on the handle, the forearm may push the door")
    ap.add_argument("--runs-dir", default="runs", help="where runs and start pools go (e.g. runs_v3)")
    ap.add_argument("--results-dir", default=None, help="report folder (default results, or results_<runs-dir>)")
    ap.add_argument("--train-eval-episodes", type=int, default=20, help="evaluation episodes during training")
    ap.add_argument("--dirs", type=int, default=32, help="ARS directions per iteration (default 32)")
    ap.add_argument("--bc", type=int, default=40, help="behaviour-cloning demonstrations (default 40)")
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 2)),
                    help="parallel simulation copies (default 16; each holds the whole scene in memory - if a "
                         "step runs out of memory it is retried with half as many)")
    ap.add_argument("--pool-episodes", type=int, default=200, help="episodes for each start-state pool")
    ap.add_argument("--eval-episodes", type=int, default=10, help="episodes per test door")
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--hand", default=None)
    ap.add_argument("--door", default=None)
    ap.add_argument("--stop", action="store_true",
                    help="ask the running run to stop cleanly at its next checkpoint (nothing is lost)")
    ap.add_argument("--stop-at", default=None, metavar="HH:MM",
                    help="stop cleanly at this time of day, e.g. 07:30 (for running only at night)")
    ap.add_argument("--status", action="store_true", help="show progress and the time left, then exit")
    ap.add_argument("--allow-sleep", action="store_true", help="do not keep Windows awake while running")
    a = ap.parse_args()
    a.seed_list = sorted(set(a.only_seeds)) if a.only_seeds else list(range(a.seeds))
    if a.stop:
        open(STOPFILE, "w").write("stop requested\n")
        lk = read_lock()
        print("stop requested - the run stops at its next checkpoint (usually within a few minutes)."
              if lk and pid_alive(lk[0]) else "no run is going; the STOP file is removed at the next start")
        return
    if a.status:
        status(a)
        return
    lk = read_lock()
    if lk and pid_alive(lk[0]) and lk[0] != os.getpid():
        print(f"another run_all is already running (pid {lk[0]}, started {lk[1]}) - not starting a second one.\n"
              f"  python run_all.py --status   shows its progress;   python run_all.py --stop   stops it cleanly")
        return
    open(LOCK, "w").write(f"{os.getpid()}|{time.strftime('%Y-%m-%d %H:%M')}")
    if os.path.exists(STOPFILE):
        os.remove(STOPFILE)
    a.stop_at = next_time(a.stop_at) if a.stop_at else None
    if a.stop_at:
        os.environ["RUNALL_STOP_AT"] = str(a.stop_at)          # the training steps stop at a checkpoint too
    else:
        os.environ.pop("RUNALL_STOP_AT", None)
    if not a.allow_sleep:
        keep_awake(True)
    try:
        _run(a)
    except StopRun as e:
        Runner(a).log(f"=== paused ({e}) - start the same command again to continue")
    finally:
        keep_awake(False)
        if read_lock() and read_lock()[0] == os.getpid():
            os.remove(LOCK)


def _run(a):
    a.model_args = (["--hand", a.hand] if a.hand else []) + (["--door", a.door] if a.door else [])
    r = Runner(a)
    tr = ["--algo", "ars", "--dirs", str(a.dirs), "--top", str(a.dirs // 2), "--workers", str(a.workers),
          "--eval-episodes", str(a.train_eval_episodes)] + (["--no-grasp", "--no-palm-push", "--no-door-wrist"]
                                                            if a.no_skills else
                                                            ["--no-grasp"] if a.no_grasp_rule else [])
    R = a.runs_dir.rstrip("/\\")
    iters = lambda task: str(a.handle_iters if task == "handle" or (task == "door" and task not in a.bc_stages)
                             else a.iters)
    bc = lambda task: (["--bc-episodes", str(a.bc)] if task in a.bc_stages else ["--tag", "scratch"])
    tag = lambda task: "" if task in a.bc_stages else "_scratch"
    M = a.mode
    r.log(f"=== run_all: mode {M}, conditions {a.conditions}, seed(s) {a.seed_list}, {a.iters} iterations "
          f"(handle {a.handle_iters}), cloning for {a.bc_stages}, skills {'OFF' if a.no_skills else 'ON'}"
          f"{' (grasp rule off)' if a.no_grasp_rule else ''}, "
          f"{a.workers} workers")

    for cond in a.conditions:
        for sd in a.seed_list:
            tg = f"{cond}_s{sd}"
            run = {t: f"{R}/{t}_ars_{cond}_{M}{tag(t)}_s{sd}" for t in ("reach", "handle", "door")}
            pool_r, pool_h = f"{R}/starts/after_reach_{M}_{tg}.pkl", f"{R}/starts/after_handle_{M}_{tg}.pkl"
            base = ["--condition", cond, "--seed", str(sd), "--action-mode", M, "--runs", R]
            steps = [
                (f"{tg}: train reach", ["train", "--task", "reach", "--iters", iters("reach")] + base + tr + bc("reach"),
                 run["reach"] + "/DONE"),
                (f"{tg}: pool after reach", ["starts", "--task", "reach", "--policy", run["reach"], "--action-mode", M,
                                             "--condition", cond, "--episodes", str(a.pool_episodes), "--out", pool_r],
                 pool_r),
                (f"{tg}: train handle", ["train", "--task", "handle", "--iters", iters("handle")] + base + tr +
                 bc("handle") + ["--starts", pool_r], run["handle"] + "/DONE"),
                (f"{tg}: pool after handle", ["starts", "--task", "handle", "--policy", run["handle"], "--action-mode", M,
                                              "--condition", cond, "--episodes", str(a.pool_episodes), "--out", pool_h],
                 pool_h),
                (f"{tg}: train door", ["train", "--task", "door", "--iters", iters("door")] + base + tr + bc("door") +
                 ["--starts", pool_h], run["door"] + "/DONE"),
                (f"{tg}: chain (all test doors)",
                 ["chain", "--reach", run["reach"], "--handle", run["handle"], "--door", run["door"], "--doors", "all",
                  "--episodes", str(a.eval_episodes), "--out", f"{R}/chain_ars_{tg}"],
                 f"{R}/chain_ars_{tg}/chain_eval.csv"),
            ]
            dirty = False                       # once a step really runs, every later step of this seed is redone
            for name_, args_, out_ in steps:
                res = r.step(name_, args_, out_, force=dirty)
                if res is False:                # failed: the rest of this seed would be built on nothing
                    r.log(f"      the remaining steps of {tg} are left for the next start (run the same command)")
                    break
                dirty = dirty or res == "ran"

    if a.sweep is not None:
        # ACTUATION SWEEP: the handle stage with fewer and fewer finger motors. Reach does not use the fingers, so
        # every scheme starts from the same reach end states (the randomized pipeline's pool)
        modes = [m for m in SWEEP_MODES if not a.sweep or m in a.sweep]
        unknown = [m for m in a.sweep if m not in SWEEP_MODES]
        if unknown:
            r.log(f"      --sweep: unknown scheme(s) {unknown}; choose from {list(SWEEP_MODES)}")
        inits = ["clone", "scratch"] if a.sweep_init == "both" else [a.sweep_init]
        for sd in a.seed_list:
            base = ["--condition", "random", "--seed", str(sd), "--runs", R]
            pool_r = f"{R}/starts/after_reach_{M}_random_s{sd}.pkl"
            if not a.dry_run and not os.path.exists(os.path.join(HERE, pool_r)):
                r.log(f"      sweep s{sd}: no reach pool yet ({pool_r}) - run the randomized pipeline for this seed first")
                continue
            for init in inits:
                for mode in modes:
                    # the pipeline's own randomized handle run already IS this scheme's run
                    if mode == M and (("handle" in a.bc_stages) == (init == "clone")):
                        continue
                    tg_ = "sweep" if init == "clone" else "scratch"
                    r.step(f"sweep s{sd}: handle, {mode} motors ({init})",
                           ["train", "--task", "handle", "--action-mode", mode, "--tag", tg_,
                            "--iters", iters("handle")] + base + tr +
                           (["--bc-episodes", str(a.bc)] if init == "clone" else []) + ["--starts", pool_r],
                           f"{R}/handle_ars_random_{mode}_{tg_}_s{sd}/DONE")

    if not a.no_baselines:
        for sd in a.seed_list:
            base = ["--condition", "random", "--seed", str(sd), "--runs", R]
            pool_r = f"{R}/starts/after_reach_{M}_random_s{sd}.pkl"
            # Q2a: the handle stage FROM SCRATCH with each action space (same starts, same budget). The main
            # pipeline's random-condition handle run is already the from-scratch run of mode M.
            for mode in ("design", "synergy", "full"):
                if mode == M and "handle" not in a.bc_stages:
                    continue
                r.step(f"Q2a s{sd}: handle from scratch, {mode} actions",
                       ["train", "--task", "handle", "--action-mode", mode, "--tag", "scratch",
                        "--iters", iters("handle")] + base + tr + ["--starts", pool_r],
                       f"{R}/handle_ars_random_{mode}_scratch_s{sd}/DONE")
            # Q2b: one policy for the whole sequence (cloned from the same controller)
            r.step(f"Q2b s{sd}: one policy for everything",
                   ["train", "--task", "full", "--action-mode", M, "--iters", str(a.handle_iters)] + base + tr +
                   ["--bc-episodes", str(a.bc)], f"{R}/full_ars_random_{M}_s{sd}/DONE")

    # evaluate every trained run on every test-door set, then report
    runs_dir = os.path.join(HERE, R)
    if os.path.isdir(runs_dir) or a.dry_run:
        names = sorted(d for d in (os.listdir(runs_dir) if os.path.isdir(runs_dir) else [])
                       if not d.startswith("chain") and os.path.exists(os.path.join(runs_dir, d, "config.json")))
        for d in names:
            ev, done = os.path.join(runs_dir, d, "eval_unseen.csv"), os.path.join(runs_dir, d, "DONE")
            stale = os.path.exists(ev) and os.path.exists(done) and os.path.getmtime(ev) < os.path.getmtime(done)
            r.step(f"evaluate {d}", ["eval", "--run", f"{R}/{d}", "--doors", "all",
                                     "--episodes", str(a.eval_episodes)], f"{R}/{d}/eval_unseen.csv", force=stale)
    res = a.results_dir or ("results" if R == "runs" else f"results_{os.path.basename(R)}")
    r.step("report", ["report", "--runs", R, "--out", res], None)
    r.log(f"=== finished in {(time.time() - r.t0) / 3600:.2f} h: {r.done} done, {r.skipped} skipped, "
          f"{len(r.failed)} failed {r.failed if r.failed else ''}")
    r.log(f"results: {res}/results.md (tables), {res}/*.png (plots)")


if __name__ == "__main__":
    main()
