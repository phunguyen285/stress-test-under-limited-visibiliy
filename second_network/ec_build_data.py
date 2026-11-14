"""Second network, stage A (run on the VM: LCSC and Mouser are not reachable from every machine).

1. LCSC numbers -> manufacturer + MPN (LCSC product pages; every answer cached in second_network/cache_lcsc/, pushed,
   so the mapping can be checked and is never queried twice). A part keeps its own manufacturer + MPN if it has one.
2. Only repositories whose hardware licence is open (ec_screen.py: licence_ok == "yes").
3. Notebook 1, cells 4-6 (names, HS 2022 category, slots), UNCHANGED, with OUT = second_network/data_ec.
4. Notebook 2 (supplier names, backups, Mouser lead times and prices, qualified network) is run by ec_vm_a.sh as a
   copy whose only change is DATA = "second_network/data_ec" (the Mouser cache is shared with the Antmicro network).

  PYTHONPATH=. python second_network/ec_build_data.py
"""
import json, os, re, time
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/data_ec"
CACHE = f"{HERE}/cache_lcsc"
os.makedirs(CACHE, exist_ok=True)
URLS = ["https://wmsc.lcsc.com/ftps/wm/product/detail?productCode={c}",
        "https://wmsc.lcsc.com/wmsc/product/detail?productCode={c}"]
HEAD = {"User-Agent": "Mozilla/5.0 (research data collection)", "Accept": "application/json"}


def lcsc(code):
    f = f"{CACHE}/{code}.json"
    if os.path.exists(f):
        return json.load(open(f))
    out = dict(code=code, manufacturer="", mpn="", catalog="", description="", source="", error="")
    for u in URLS:
        try:
            r = requests.get(u.format(c=code), headers=HEAD, timeout=30)
            js = r.json()
            res = js.get("result") or {}
            if res.get("productModel"):
                out.update(manufacturer=res.get("brandNameEn", ""), mpn=res.get("productModel", ""),
                           catalog=res.get("catalogName", "") or res.get("parentCatalogName", ""),
                           description=res.get("productIntroEn", "") or res.get("productDescEn", "") or "",
                           source=u.split("?")[0], error="")
                break
            out["error"] = f"{u.split('?')[0]}: no product ({str(js)[:120]})"
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {str(e)[:150]}"
        time.sleep(0.5)
    out["date"] = time.strftime("%Y-%m-%d")
    if out["mpn"] or "no product" in out["error"]:      # a network error is not cached: it is retried next run
        json.dump(out, open(f, "w"))
    return out


S = pd.read_csv(f"{OUT}/repo_screening.csv", keep_default_na=False)
ok = set(S[(S.decision == "included") & (S.licence_ok == "yes")].repo)
P = pd.read_csv(f"{OUT}/bom_parts_raw.csv", keep_default_na=False, dtype=str)
P = P[P.repo.isin(ok)].copy()
codes = sorted({c.strip().upper() for c in P.lcsc if re.fullmatch(r"C\d+", c.strip().upper())})
print(f"{len(ok)} repositories with an open hardware licence, {P['product'].nunique()} products, {len(codes)} LCSC numbers")
M = pd.DataFrame([lcsc(c) for c in codes])
M.to_csv(f"{OUT}/lcsc_mapping.csv", index=False)
print(f"LCSC numbers resolved: {int((M.mpn != '').sum())} of {len(M)}")
if (M.mpn == "").all():
    raise SystemExit("no LCSC number could be resolved: check the network (wmsc.lcsc.com) and the errors in lcsc_mapping.csv")
m = M.set_index("code")
code = P.lcsc.str.strip().str.upper()
need = (P.mpn.str.strip() == "") | (P.manufacturer.str.strip() == "")
P["mpn_source"] = "bom"
P.loc[need & code.isin(m.index), "mpn_source"] = "lcsc"
P.loc[need, "manufacturer"] = code[need].map(m.manufacturer).fillna("")
P.loc[need, "mpn"] = code[need].map(m.mpn).fillna("")
P.loc[(P.description == "") & code.isin(m.index), "description"] = code.map(m.description).fillna("")
P.to_csv(f"{OUT}/bom_parts_resolved.csv", index=False)

# notebook 1, cells 4-6, unchanged
nb = json.load(open(f"{HERE}/../1_map_antmicro_network.ipynb"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
S2 = S[S.repo.isin(ok)]
g = dict(PARTS=P.drop(columns=["mpn_source"]), OUT=OUT, COMMITS=S2.set_index("repo").commit.to_dict(), display=print)
exec("import os, re, json, subprocess, glob\nfrom collections import Counter, defaultdict\nimport numpy as np\n"
     "import pandas as pd", g)
for c in cells[4:7]:
    exec(c, g)
S2[["repo", "commit"]].to_csv(f"{OUT}/repos_used.csv", index=False)
print("stage A, notebook 1 part: done")
