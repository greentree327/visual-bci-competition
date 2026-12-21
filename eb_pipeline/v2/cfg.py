"""Path / thread configuration shared by every v2 module.

All locations come from environment variables (or from the common CLI flags parsed by `cfg.parse`), never from
hard-coded absolute paths:

  SICLINK_DATA      official competition data dir (contains train/, test/)          [--data]
  SICLINK_CACHE     dir for the 5-ms spike-count cache written by prep.py           [--cache]
  SICLINK_WORK      dir for intermediate outputs (encoder preds, LLs, assignments)  [--work]
  SICLINK_FONT      SourceHanSansSC-Regular.otf (v2.005)                             [--font]
  SICLINK_LEVEL1    level-1.txt (default: eb_pipeline/level-1.txt)                   [--level1]
  SICLINK_SCORER    dir of the official baseline repo (contains src/ocf)            [--scorer]  (only for proxies / U calibration)
  SICLINK_THREADS   torch / BLAS threads (default 1)                                 [--threads]
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EB = os.path.dirname(HERE)                       # eb_pipeline/
REPO = os.path.dirname(EB)
DATA = os.environ.get("SICLINK_DATA", os.path.join(REPO, "data", "official"))
CACHE = os.environ.get("SICLINK_CACHE", os.path.join(REPO, "work", "cache"))
WORK = os.environ.get("SICLINK_WORK", os.path.join(REPO, "work", "v2"))
FONT = os.environ.get("SICLINK_FONT", os.path.join(REPO, "data", "font", "SourceHanSansSC-Regular.otf"))
LEVEL1 = os.environ.get("SICLINK_LEVEL1", os.path.join(EB, "level-1.txt"))
SCORER = os.environ.get("SICLINK_SCORER", os.path.join(REPO, "baseline"))
THREADS = int(os.environ.get("SICLINK_THREADS", "1"))
MICE = {"mice1": 134, "mice2": 78}


def set_threads(n=None):
    global THREADS
    if n is not None:
        THREADS = int(n)
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(THREADS)
    import torch
    torch.set_num_threads(THREADS)


def parser(desc=""):
    ap = argparse.ArgumentParser(description=desc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data"); ap.add_argument("--cache"); ap.add_argument("--work"); ap.add_argument("--font")
    ap.add_argument("--level1"); ap.add_argument("--scorer"); ap.add_argument("--threads", type=int)
    return ap


def parse(ap=None, argv=None):
    """Parse the common flags, update the module-level paths, create CACHE/WORK and set the thread count."""
    global DATA, CACHE, WORK, FONT, LEVEL1, SCORER
    ap = ap or parser()
    a = ap.parse_args(argv)
    DATA = a.data or DATA; CACHE = a.cache or CACHE; WORK = a.work or WORK; FONT = a.font or FONT
    LEVEL1 = a.level1 or LEVEL1; SCORER = a.scorer or SCORER
    os.makedirs(CACHE, exist_ok=True); os.makedirs(WORK, exist_ok=True)
    set_threads(a.threads)
    return a


def cache(name):
    return os.path.join(CACHE, name)


def work(name):
    p = os.path.join(WORK, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def official_scorer():
    """Returns the official OCF `score(pred, truth)` function (batch of images)."""
    if SCORER not in sys.path:
        sys.path.insert(0, SCORER)
    from src.ocf.score import score
    return score
