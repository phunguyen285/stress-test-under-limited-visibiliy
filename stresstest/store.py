"""Where single runs live: cfg.runs/<step> locally, mirrored in the bucket cfg.bucket/<step> (gcloud storage).
Results (small) are in git under cfg.results; nothing here touches them."""
import os
import shutil
import subprocess


def _gcloud():
    return shutil.which("gcloud")


def pull(cfg, step, files=None):
    """Copy runs from the bucket: the whole step folder (files=None) or only the listed file names. Files already on
    disk are kept. Returns the number of files asked for that are on disk afterwards."""
    local = cfg.run_dir(step)
    os.makedirs(local, exist_ok=True)
    if not _gcloud():
        print("gcloud not available: runs are read from disk only")
    elif files is None:
        subprocess.run(["gcloud", "storage", "rsync", "--recursive", f"{cfg.bucket}/{step}", local], check=False)
    else:
        need = [f for f in files if not os.path.exists(f"{local}/{f}")]
        if need:
            subprocess.run(["gcloud", "storage", "cp", *[f"{cfg.bucket}/{step}/{f}" for f in need], local + "/"],
                           check=False)
    return sum(os.path.exists(f"{local}/{f}") for f in files) if files is not None else None


def push(cfg, step):
    """Copy every run file of a step to the bucket (new and changed files only)."""
    if not _gcloud():
        print("gcloud not available: runs stay on disk only")
        return False
    r = subprocess.run(["gcloud", "storage", "rsync", "--recursive", cfg.run_dir(step), f"{cfg.bucket}/{step}"])
    return r.returncode == 0
