"""recovery-loop: everything from the command line.

    recovery-loop doctor              does this computer have what it needs?
    recovery-loop quick               the whole loop in small (about 10 minutes), to see that it works
    recovery-loop fit                 three test movements on the "robot", then fit the twin to them
    recovery-loop skills              find out what goes wrong, let a language model write the ways out
    recovery-loop run                 the full experiment (about an hour and a half per repeat, one repeat per processor core at a time)
    recovery-loop scores              tables with ranges, and the check against the pass marks
    recovery-loop penalty             does the robot learn from broken bulbs? The third experiment (about an hour per repeat and processor core)
    recovery-loop watch               one job as a film, or live in a window
    recovery-loop export              the recordings as LeRobot datasets with camera pictures
    recovery-loop drive MODEL         let a model that was trained with LeRobot do the job
"""
from __future__ import annotations

import argparse
import collections
import glob
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FIT = os.path.join(HERE, "twin_fit.json")          # the fit that came with the project. `recovery-loop fit` writes your own
TRAINED = os.path.join(HERE, "trained")            # trained models that came with the project, for `recovery-loop watch`


def believed(path=None):
    """the fitted twin"""
    from .fit import load
    return load(path or ("runs/fit.json" if os.path.exists("runs/fit.json") else FIT))


def newest(folder=None):
    """the folder of the last finished run"""
    if folder:
        return folder
    R = sorted(glob.glob("runs/*/repeat_*/result.json"), key=os.path.getmtime)
    if not R:
        raise SystemExit("No run found in runs/. Start with:  recovery-loop quick")
    return os.path.dirname(os.path.dirname(R[-1]))


# ---------------------------------------------------------------- the commands
def doctor(a):
    import platform
    import shutil
    ok = True

    def line(good, name, text, need=True):
        nonlocal ok
        ok &= bool(good) or not need
        print(f"  {'ok     ' if good else 'MISSING' if need else 'not there'}  {name:16s} {text}")

    line(sys.version_info >= (3, 10), "Python", platform.python_version())
    import mujoco
    import numpy
    import torch
    line(True, "MuJoCo", mujoco.__version__)
    line(True, "numpy", numpy.__version__)
    line(True, "PyTorch", torch.__version__)
    line(torch.cuda.is_available(), "graphics card", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none found. The loop does not need one", need=False)
    from .work import cores
    line(True, "processor", f"{os.cpu_count()} cores reported, {cores()} things at the same time (export RECOVERY_CORES=... to change that)")
    from .demos import normal_job
    t = time.time()
    r = normal_job(0)
    line(r is not None, "physics", f"one job of {r.about['seconds']:.0f} s took {time.time() - t:.1f} s" if r else "the test job failed")
    try:
        from .picture import Artist
        t = time.time()
        A = Artist(height=128, width=128)
        A.pose(r, 0)
        A.now("front")
        line(True, "drawing", "works")
    except Exception as e:
        line(False, "drawing", str(e).splitlines()[0], need=False)
    try:
        from .picture import ffmpeg
        line(True, "ffmpeg", ffmpeg(), need=False)
    except RuntimeError as e:
        line(False, "ffmpeg", str(e), need=False)
    for m, why in (("pyarrow", "for the LeRobot export"), ("cv2", "for pictures in films and for the vision-language monitor"), ("lerobot", "only if you want to train LeRobot models on the export")):
        try:
            __import__(m)
            line(True, m, why, need=False)
        except ImportError:
            line(False, m, why, need=False)
    line(shutil.which("ollama"), "ollama", "only if a model on your own computer shall write ways out or watch", need=False)
    print("\nEverything needed is there. Next:  recovery-loop quick" if ok else "\nSomething needed is missing, see above.")
    return 0 if ok else 1


def quick(a):
    from .campaign import SMALL, SMALL_BOOK, run
    out = a.out or "runs/quick"
    print("The whole loop in small: few recordings, short training, few tests. The numbers that come out are only good for seeing that it works.\n")
    R = run(a.seed, believed(), SMALL, SMALL_BOOK, out=out)
    print(f"\nDone in {R['took_minutes']} minutes. Everything is in {out}/repeat_{a.seed}. Have a look at a job:\n"
          f"    recovery-loop watch --run {out}\nThe full experiment:\n    recovery-loop run")


def fit(a):
    from . import fit as F
    t = time.time()
    p, report = F.fit()
    out = a.out or "runs/fit.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    F.save(p, report, out)
    print(f"{p}\nwritten to {out} in {time.time() - t:.0f} s. From now on the other commands use it")


def skills(a):
    """steps 1 and 2 of the loop"""
    import torch

    from . import agent, discover
    from .demos import normal_jobs
    from .policy import state, train
    p, out = believed(), a.out or "runs/skills"
    os.makedirs(out, exist_ok=True)
    f = os.path.join(out, "first_model.pt")
    if os.path.exists(f):
        sd = torch.load(f)
    else:
        print("recording 40 normal jobs in the twin and training the first model ...", flush=True)
        sd = state(train(normal_jobs(range(1000, 1040), p))[0])
        torch.save(sd, f)
    brain = None
    if a.brain != "none":
        brain = (lambda k: agent.who("files", folder=os.path.join(out, "questions", k))) if a.brain == "files" else agent.who(a.brain, a.model, a.url)
    folder = agent.found_folder() if a.keep else os.path.join(out, "found")
    os.makedirs(folder, exist_ok=True)
    known = os.path.join(HERE, "skills", "known") if a.keep or a.brain == "none" else None
    if not known:
        print("starting with nothing: the ways out that came with the project are not used here")
    discover.discover(sd, range(100_000, 100_000 + a.jobs), brain, physics=p, out=out, folder=folder, attempts=a.attempts, least=a.least, known=known)
    print(f"programs and plan: {folder}\nall attempts: {out}")


def run(a):
    from .campaign import Plan, Rulebook, spread_out
    from .scores import save
    out = a.out or "runs/full"
    os.makedirs(out, exist_ok=True)
    spread_out(range(a.first, a.first + a.repeats), believed(), Plan(homework=a.homework, practice=a.practice), Rulebook(), out)
    print(open(save(out)).read())


def penalty(a):
    from .penalty import run as go
    from .penalty import save
    out = a.out or "runs/penalty"
    print(open(save(out) if a.show else go(range(a.first, a.first + a.repeats), believed(), out=out)).read())


def scores(a):
    from .scores import save
    print(open(save(newest(a.run), a.out)).read())


def watch(a):
    from .watch import watch as show
    show(a)


def export(a):
    from .export import export as write
    from .recording import load
    folder = newest(a.run)
    D = [os.path.join(folder, f"repeat_{a.seed}")] if a.seed is not None else sorted(glob.glob(os.path.join(folder, "repeat_*")))
    task, rec, practice = [], [], []
    for d in D:
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            name = os.path.basename(f)
            if name.startswith("second_chances_no"):                 # only for the comparison in the third experiment
                continue
            for r in load(f):
                s = r.about["source"]
                (practice if name in ("practice.npz", "second_chances.npz") else task if s in ("twin job", "success", "expand") else
                 rec if s in ("twin way out", "homework", "recover", "auto") else []).append(r)
    rec += [r for r in practice if r.about["source"] == "second chance"]      # these worked, and the recovery model copies them
    out = a.out or os.path.join(folder, "lerobot")
    cams = () if a.no_pictures else ("front", "wrist")
    for name, R in (("task", task), ("recovery", rec), ("practice", practice)):
        if a.each:                                                  # the same number of every kind, mixed over all repeats
            n = collections.Counter()
            random.Random(0).shuffle(R)
            R = [r for r in R if (n.update([(r.about["source"], r.about["instruction"])]) or n[r.about["source"], r.about["instruction"]] <= a.each)]
        if R:
            write(R[:a.most] if a.most else R, os.path.join(out, name), cams, a.size, shadows=a.shadows)


def drive(a):
    from .lerobot_pilot import drive as go
    go(a.model, a.jobs, a.first, not a.calm)


def main(argv=None):
    p = argparse.ArgumentParser(prog="recovery-loop", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S = p.add_subparsers(dest="command", required=True, metavar="command")

    def add(name, f, text):
        q = S.add_parser(name, help=text, description=f.__doc__ or text)
        q.set_defaults(f=f)
        return q

    add("doctor", doctor, "does this computer have what it needs?")
    q = add("quick", quick, "the whole loop in small, about 10 minutes")
    q.add_argument("--seed", type=int, default=900)
    q.add_argument("--out")
    q = add("fit", fit, "fit the twin to three test movements")
    q.add_argument("--out")
    q = add("skills", skills, "find what goes wrong and get ways out written")
    q.add_argument("--brain", choices=["none", "files", "openai", "anthropic"], default="files", help="files: questions and answers as text files, works with any chat. openai: any server with that format, for example Ollama. none: only count what goes wrong and test the ways out that came with the project")
    q.add_argument("--model", help="name of the language model")
    q.add_argument("--url", help="address of the server, default http://localhost:11434/v1 (Ollama)")
    q.add_argument("--jobs", type=int, default=400, help="jobs in the twin")
    q.add_argument("--least", type=int, default=6, help="a kind of trouble must have happened this often")
    q.add_argument("--attempts", type=int, default=5)
    q.add_argument("--keep", action="store_true", help="start with the ways out that came with the project, and put new programs into recovery_loop/skills/found, so that all other commands use them")
    q.add_argument("--out")
    q = add("run", run, "the full experiment")
    q.add_argument("--repeats", type=int, default=6)
    q.add_argument("--first", type=int, default=0, help="number of the first repeat")
    q.add_argument("--homework", type=int, default=160, help="recordings in the twin after every round, of what the recovery model could not do. 0: as in the first experiment")
    q.add_argument("--out")
    q.add_argument("--practice", type=int, default=1500, help="tries of the recovery model in the twin, with bulbs that break, before it goes on the robot. 0: none")
    q = add("penalty", penalty, "the third experiment: count broken bulbs with and without the penalty")
    q.add_argument("--repeats", type=int, default=6)
    q.add_argument("--first", type=int, default=20, help="number of the first repeat")
    q.add_argument("--show", action="store_true", help="only the tables of what is already there")
    q.add_argument("--out")
    q = add("scores", scores, "tables with ranges")
    q.add_argument("run", nargs="?", help="folder of the run, default: the last one")
    q.add_argument("--out")
    q = add("watch", watch, "one job as a film or live")
    q.add_argument("--run", help="folder of a run of yours, for example runs/quick. Default: the trained models that came with the project")
    q.add_argument("--repeat", type=int, help="which repeat, default: the first one")
    q.add_argument("--who", default="after the rounds + recovery model, then programs", help="which of the trained systems")
    q.add_argument("--seed", type=int, default=36, help="start of the job")
    q.add_argument("--calm", action="store_true", help="no knock")
    q.add_argument("--person", action="store_true", help="the stand-in person helps")
    q.add_argument("--live", action="store_true", help="in a window instead of a film")
    q.add_argument("--camera", default="front", choices=["front", "wrist", "room"], help="room: from further away, so that the floor is in the picture")
    q.add_argument("--fps", type=int, default=25, help="pictures per second. 10 draws faster")
    q.add_argument("--height", type=int, default=720)
    q.add_argument("--eyes", metavar="MODEL", help="let a vision-language model be the monitor, for example qwen3-vl:4b with Ollama")
    q.add_argument("--url", help="address of its server, default http://localhost:11434/v1")
    q.add_argument("--out", default="runs/job.mp4")
    q = add("export", export, "recordings as LeRobot datasets")
    q.add_argument("--run", help="folder of a run, default: the last one")
    q.add_argument("--seed", type=int, help="only this repeat")
    q.add_argument("--most", type=int, help="at most so many recordings per dataset")
    q.add_argument("--each", type=int, help="at most so many recordings per source and sentence, for a small mixed sample")
    q.add_argument("--size", type=int, default=224)
    q.add_argument("--shadows", action="store_true", help="nicer pictures, slow without a graphics card")
    q.add_argument("--no-pictures", action="store_true")
    q.add_argument("--out")
    q = add("drive", drive, "let a model that was trained with LeRobot do the job")
    q.add_argument("model", help="folder with the trained model (.../pretrained_model)")
    q.add_argument("--jobs", type=int, default=10)
    q.add_argument("--first", type=int, default=1)
    q.add_argument("--calm", action="store_true", help="no knock")
    a = p.parse_args(argv)
    return a.f(a) or 0


if __name__ == "__main__":
    sys.exit(main())
