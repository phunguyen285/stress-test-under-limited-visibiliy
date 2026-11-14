"""Second network: screening of the Electronic Cats repositories (github.com/ElectronicCats) with the SAME code as the
Antmicro network (notebook 1_map_antmicro_network.ipynb, cells 1-3, executed unchanged except for the four points
marked OVERRIDE below). Simulates nothing; writes second_network/data_ec/.

OVERRIDE 1  ORG, OUT, WORKDIR point to Electronic Cats.
OVERRIDE 2  the repository listing comes from ec_repos_listing.tsv (GitHub search API, non-fork public repositories),
            because api.github.com/orgs is not reachable from every machine.
OVERRIDE 3  Electronic Cats often names the part by its LCSC number instead of manufacturer + MPN; the LCSC number
            is read as an extra field and a board counts as having part numbers if a part has an MPN OR an LCSC
            number (the LCSC numbers are resolved to manufacturer + MPN later, on the VM).
OVERRIDE 4  licence: besides GitHub's licence of the repository, every licence file (LICENSE*, COPYING*, in any
            folder) is read and classified; a repository is usable only if an open licence covers its hardware.

  PYTHONPATH=. python second_network/ec_screen.py
"""
import json, os, re, glob
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
nb = json.load(open(os.path.join(HERE, "..", "1_map_antmicro_network.ipynb")))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

c1 = cells[1]
c1 = c1.replace('WORKDIR = "antmicro_repos"', f'WORKDIR = "{HERE}/ec_repos"')
c1 = c1.replace('OUT = "data"', f'OUT = "{HERE}/data_ec"')
c1 = c1.replace('ORG = "antmicro"', 'ORG = "ElectronicCats"')                                     # OVERRIDE 1
assert "ElectronicCats" in c1 and "ec_repos" in c1
c2 = cells[2].replace("listing = list_org_repos()", "listing = LISTING")
# OVERRIDE 4 (first half): the repository's GitHub licence is often the FIRMWARE licence (GPL); the hardware has its
# own licence file (LICENSE_HARDWARE, CERN-OHL). Every repository is therefore read, and the licence files decide below.
# (In the Antmicro screening no repository with hardware files was excluded for its licence, so this leaves it unchanged.)
c1 = c1.replace('"CERN-OHL-P-2.0"', '"GPL-3.0", "AGPL-3.0", "LGPL-2.1", "GPL-2.0", "CERN-OHL-P-2.0"')
assert "LISTING" in c2
c3 = cells[3]
c3 = c3.replace('"description": ["ki_description", "Description"]}',
                '"description": ["ki_description", "Description"],\n'
                '          "lcsc": ["LCSC", "LCSC#", "LCSC Part", "LCSC Part #", "LCSC Part Number", "LCSC PN", "JLCPCB",'
                ' "JLCPCB Part", "JLC", "JLCPCB Part #", "JLC Part"]}')                       # OVERRIDE 3
c3 = c3.replace('return float((c.mpn != "").mean()) if len(c) else 0.0',
                'return float(((c.mpn != "") | (c.get("lcsc", "") != "")).mean()) if len(c) else 0.0')
c3 = c3.replace('with_mpn=int((d.mpn != "").sum()) if len(d) else 0,',
                'with_mpn=int(((d.mpn != "") | (d.get("lcsc", "") != "")).sum()) if len(d) else 0,')
assert c3.count("lcsc") >= 3

L = pd.read_csv(os.path.join(HERE, "ec_repos_listing.tsv"), sep="\t", header=None, dtype=str, keep_default_na=False,
                names=["repo", "license", "fork", "archived", "default_branch", "pushed_at", "description"])
L["fork"], L["archived"] = L.fork.eq("true"), L.archived.eq("true")
g = dict(LISTING=L, display=print)
c1 = c1.replace("from IPython.display import display", "")
for c in (c1, c2, c3):
    exec(c, g)
OUT, WORKDIR, SCREEN, PARTS = g["OUT"], g["WORKDIR"], g["SCREEN"], g["PARTS"]

# OVERRIDE 4: every licence file of the repository, at the commit used
KINDS = [("CERN-OHL-S", r"CERN.{0,40}(OHL|Open Hardware).{0,40}(-S|Strongly)"), ("CERN-OHL-W", r"CERN.{0,40}(OHL|Open Hardware).{0,40}(-W|Weakly)"),
         ("CERN-OHL-P", r"CERN.{0,40}(OHL|Open Hardware).{0,40}(-P|Permissive)"), ("CERN-OHL-1.2", r"CERN (OHL|Open Hardware Licen[cs]e).{0,30}(v|version)\s*1\.2"),
         ("CC-BY-SA-4.0", r"Attribution-ShareAlike 4\.0"), ("CC-BY-SA-3.0", r"Attribution-ShareAlike 3\.0"),
         ("CC-BY-4.0", r"Attribution 4\.0 International"), ("CC-BY-NC", r"Attribution-NonCommercial|CC[ -]BY-NC|creativecommons\.org/licenses/by-nc"),
         ("TAPR-OHL", r"TAPR Open Hardware"), ("Solderpad", r"Solderpad"), ("AGPL-3.0", r"GNU AFFERO GENERAL PUBLIC LICENSE"),
         ("GPL-3.0", r"GNU GENERAL PUBLIC LICENSE\s+Version 3"), ("GPL-2.0", r"GNU GENERAL PUBLIC LICENSE\s+Version 2"),
         ("LGPL", r"GNU LESSER GENERAL PUBLIC"), ("MIT", r"Permission is hereby granted, free of charge"),
         ("Apache-2.0", r"Apache License\s+Version 2\.0"), ("BSD", r"Redistribution and use in source and binary forms")]
OPEN = {k for k, _ in KINDS} - {"CC-BY-NC"}


def licence_files(repo, commit):
    path = os.path.join(WORKDIR, repo)
    if not commit or not os.path.isdir(path):
        return []
    files = g["git"]("ls-tree", "-r", "--name-only", commit, cwd=path).splitlines()
    lic = [f for f in files if re.match(r"(LICEN[CS]E|COPYING)", os.path.basename(f), re.I)]
    out = []
    for f in lic:
        try:
            t = g["git"]("show", f"{commit}:{f}", cwd=path)[:20000]
        except Exception:
            t = ""
        kind = next((k for k, pat in KINDS if re.search(pat, t, re.I | re.S)), "unrecognised")
        out.append((f, kind))
    return out


rows = []
for r in SCREEN.itertuples():
    files = licence_files(r.repo, r.commit) if r.decision == "included" else []
    kinds = sorted({k for _, k in files})
    hw = [k for f, k in files if re.search(r"hard|hw", f, re.I)]
    rows.append(dict(repo=r.repo, licence_files="; ".join(f"{f}={k}" for f, k in files), licence_kinds=",".join(kinds),
                     hardware_licence=",".join(sorted(set(hw)))))
LIC = pd.DataFrame(rows)
SCREEN = SCREEN.merge(LIC, on="repo")


def usable(r):
    if r.decision != "included":
        return "no", r.reason
    if "CC-BY-NC" in r.licence_kinds:
        return "no", "non-commercial licence"
    if r.hardware_licence:
        ok = all(k in OPEN for k in r.hardware_licence.split(","))
        return ("yes", f"hardware licence {r.hardware_licence}") if ok else ("check", f"hardware licence {r.hardware_licence}")
    kinds = [k for k in r.licence_kinds.split(",") if k]
    if r.license and r.license not in ("NOASSERTION", ""):
        return "yes", f"repository licence {r.license} (GitHub)"
    if kinds and all(k in OPEN for k in kinds):
        return "yes", f"licence file {','.join(kinds)}"
    if kinds:
        return "check", f"licence file not recognised ({r.licence_files})"
    return "no", "no licence: all rights reserved"


SCREEN[["licence_ok", "licence_reason"]] = [usable(r) for r in SCREEN.itertuples()]
SCREEN.to_csv(f"{OUT}/repo_screening.csv", index=False)
PARTS.to_csv(f"{OUT}/bom_parts_raw.csv", index=False)
inc = SCREEN[SCREEN.decision == "included"]
print(f"\nrepositories {len(SCREEN)}; with hardware and part numbers {len(inc)}")
print(inc.licence_ok.value_counts().to_string())
ok = set(inc[inc.licence_ok == "yes"].repo)
P = PARTS[PARTS.repo.isin(ok)]
print(f"products (open licence) {P['product'].nunique()}; placed parts {len(P)}; with manufacturer+MPN "
      f"{int(((P.mpn != '') & (P.manufacturer != '')).sum())}; LCSC only {int(((P.mpn == '') & (P.lcsc != '')).sum())}")
