"""Line-level data, streamed over HTTPS into memory (nothing is written to disk).

Source: replication package of Salzano et al. (Empirical Software Engineering 31 (2026) 143),
github.com/fsalzano/Empirical-Analysis-of-Vulnerability-Detection-Tools-for-Solidity-Smart-Contracts.
csvs/sample_of_interest_with_code.csv gives, per contract, the source code and the manually annotated vulnerable
lines ("<line>: <class>; ..."); gpt_analysis/*.json give GPT-4o's reported lines.
"""
import io, json, re, urllib.request
import pandas as pd

REPO = "fsalzano/Empirical-Analysis-of-Vulnerability-Detection-Tools-for-Solidity-Smart-Contracts"
BASE = f"https://raw.githubusercontent.com/{REPO}/main/"
CLASSES = ["access_control", "arithmetic", "denial_service", "reentrancy", "unchecked_low_calls", "bad_randomness",
           "front_running", "time_manipulation"]
GPT_NAMES = {"reentrancy": "reentrancy", "access control": "access_control", "access_control": "access_control",
             "arithmetic": "arithmetic", "unchecked": "unchecked_low_calls", "unchecked_low_level_calls": "unchecked_low_calls",
             "front running": "front_running", "front_running": "front_running", "denial of service": "denial_service",
             "denial_of_service": "denial_service", "time manipulation": "time_manipulation",
             "time_manipulation": "time_manipulation", "bad randomness": "bad_randomness", "bad_randomness": "bad_randomness"}


def fetch(path, timeout=300):
    req = urllib.request.Request(BASE + path, headers={"User-Agent": "research-client"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def _norm(s):
    return re.sub(r"\s+", "", str(s))


def load():
    """Returns contracts: DataFrame(index=id; source, code), labels: {id: {line(1-based): set(classes)}},
    gpt: {id: {line: set(classes)}} for the contracts GPT-4o was run on (empty dict = GPT-4o reported nothing)."""
    s = pd.read_csv(io.BytesIO(fetch("csvs/sample_of_interest_with_code.csv"))).drop_duplicates("contract")
    s = s.set_index("contract").sort_index()
    labels = {}
    for k, tag in s.tag.items():
        d = {}
        for ln, c in re.findall(r"(\d+):\s*([A-Za-z_ ]+?)\s*;", str(tag)):
            if c in CLASSES:
                d.setdefault(int(ln), set()).add(c)
        labels[k] = d
    contracts = pd.DataFrame({"source": s.label, "code": s.contract_code.astype(str)})

    gpt, unresolved = {}, 0
    for f in ("gpt_analysis/sb_gpt_results.json", "gpt_analysis/sb_gpt_curated_results.json"):
        for x in json.loads(fetch(f)):
            k = re.sub(r"\.sol$", "", str(x.get("name", "")))
            if k not in contracts.index:
                continue
            d = gpt.setdefault(k, {})
            c = GPT_NAMES.get(str(x.get("vulnerability", "")).strip().lower())
            if not c:
                continue
            lines = contracts.loc[k, "code"].split("\n")
            ln = x.get("line")
            try:
                ln = int(str(ln).split(",")[0].split("-")[0])
            except (TypeError, ValueError):
                ln = None
            if ln is None or not (1 <= ln <= len(lines)):
                snip = _norm(x.get("code", ""))[:40]       # locate the reported code snippet
                ln = next((i + 1 for i, L in enumerate(lines) if snip and _norm(L) and
                           (snip in _norm(L) or _norm(L) in snip and len(_norm(L)) > 10)), None)
            if ln is None:
                unresolved += 1; continue
            d.setdefault(ln, set()).add(c)
    return contracts, labels, gpt, unresolved
