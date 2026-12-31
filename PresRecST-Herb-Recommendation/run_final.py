"""Replay the frozen prediction pipeline. Run with Python 3.12, without -O."""
from pathlib import Path
import argparse, datetime, hashlib, json, os, platform, shutil, sys, subprocess, time
from importlib.metadata import version, PackageNotFoundError

BASE = Path(__file__).resolve().parent
PROJECT = BASE / "project"
CACHE_FILES = ["posterior.npz", "r6.npy", "v2_f1.npy", "v2_mid.npy",
               "v2_hi.npy", "v3_f1.npy", "v3_mid.npy"]
def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Root containing presrecst_lab/cache_* for rebuilding predictions")
    parser.add_argument("--cache", type=Path, default=BASE / "base_cache", help="Seven-file compact input")
    parser.add_argument("--run", type=Path, default=BASE / "runs" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--work", type=Path, help="New temporary directory, not the input cache")
    a = parser.parse_args()
    run = a.run.resolve()
    work = (a.work or run / "work").resolve()
    if run.exists() or work.exists():
        parser.error("Choose a new run/work path. Existing runs are read-only.")
    work.mkdir(parents=True)
    logs = run / "logs"
    logs.mkdir(parents=True)
    result = run / "results"
    result.mkdir()
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONOPTIMIZE", None)
    def record(s):
        with (logs / "run.log").open("a",encoding="utf8") as f:
            print(stamp(),s,file=f)
        print(stamp(),s,flush=True)
    def execute(label, cmd):
        record("START " + label + " " + subprocess.list2cmdline([str(i) for i in cmd]))
        t = time.monotonic()
        with (logs / (label+".log")).open("wb") as log:
            r = subprocess.run(cmd,cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT)
        record(f"END {label} exit={r.returncode} seconds={time.monotonic()-t:.2f}")
        if r.returncode:
            raise SystemExit("See " + str(logs/(label+".log")))
    py = [sys.executable, "-B", "-X", "utf8", "-u"]
    record(platform.platform()+" "+sys.version.replace("\n"," "))
    for package in ["numpy","scipy","scikit-learn","torch"]:
        try: record(package+"=="+version(package))
        except PackageNotFoundError: record(package+" not installed")
    if a.source:
        src = a.source.resolve()
        for name in ["cache_block","cache_test_block","cache_test_full100","cache_test_full100_ms"]:
            if not (src/"presrecst_lab"/name).is_dir(): raise FileNotFoundError(name)
        for d in ["features","data"]:
            for p in (PROJECT/d).glob("*"):
                if p.is_file() and digest(p)!=digest(src/d/p.name):raise ValueError("Different input: "+p.name)
        execute("01_prepare",py+["r8/prepare.py","--root",src,"--work",work])
    else:
        for name in CACHE_FILES:
            source = a.cache.resolve()/name
            if not source.is_file(): raise SystemExit("Missing "+str(source)+". Extract the offline package or use --source.")
            shutil.copyfile(source,work/name)
        record("Loaded seven prepared input files")
    hashes={n:digest(work/n) for n in CACHE_FILES}
    (logs/"cache_sha256.json").write_text(json.dumps(hashes,indent=2),encoding="utf8")
    if not a.source and (BASE/"checks/base_cache.json").exists():
        if hashes!=json.loads((BASE/"checks/base_cache.json").read_text(encoding="utf8")):
            raise ValueError("Input cache digest mismatch")
    execute("02_predict",py+["r9/build_b.py","--work",work,"--out",result])
    execute("03_verify",py+[BASE/"verify.py","--result",result])
    record("PASS: final CSV is byte-identical to the archived submission; SHA-256="+digest(result/"R9_B.csv"))
if __name__=="__main__":
    main()
