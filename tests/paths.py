"""Where each file of the reference (paths before the reorganisation) lives now."""
RENAMES = [   # (old prefix, new prefix), longest first
    ("data/generated/stage1/", "results/antmicro/stage1/"),
    ("report/repredict/paper/", "results/antmicro/update/paper/"),
    ("report/generation/", "results/antmicro/generation/"),
    ("report/ground_truth/", "results/antmicro/ground_truth/"),
    ("report/experiment/", "results/antmicro/experiment/"),
    ("report/variants/", "results/antmicro/robustness/"),
    ("report/demand/", "results/antmicro/demand/"),
    ("report/tables/", "results/antmicro/tables/"),
    ("report/figures/", "results/antmicro/figures/"),
    ("report/paper/", "results/antmicro/tables/"),
    ("report/walkthrough/", "results/antmicro/walkthrough/"),
    ("report/numbers.", "results/antmicro/numbers."),
    ("report/manifest.csv", "results/antmicro/manifest.csv"),
    ("data/", "results/antmicro/network/"),
]
DROPPED = ("report/repredict/supplier_first/", "report/vm_logs/", "report/bias/")   # exploratory, deleted in phase 5


def new_path(old):
    if old.startswith(DROPPED):
        return None
    if old.startswith("report/experiment/") and ("_check." in old or old.endswith("check_run_checks.csv")) \
            and not old.endswith("runs_sample_check.csv"):
        return None                               # outputs of the one-sample check run before the main run: not results
    for a, b in RENAMES:
        if old.startswith(a):
            return b + old[len(a):]
    return old
