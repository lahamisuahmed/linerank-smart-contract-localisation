"""Data accounting (annotated lines from the source file down to the evaluated candidate lines) and the GPT-4o subset.
Writes results/accounting.json."""
import io, json, os, re, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lineloc import data, features as F

raw = pd.read_csv(io.BytesIO(data.fetch("csvs/sample_of_interest_with_code.csv")))
contracts, labels, gpt, unresolved = data.load()
acc = dict(rows_in_file=len(raw), unique_contracts=len(contracts), repeated_rows=len(raw) - len(contracts))

tags_all = tags_other = 0
for tag in contracts.index.map(lambda k: raw[raw.contract == k].tag.iloc[0]):
    for ln, c in re.findall(r"(\d+):\s*([A-Za-z_ ]+?)\s*;", str(tag)):
        tags_all += 1; tags_other += c not in data.CLASSES
acc.update(tags_total=tags_all, tags_outside_eight_classes=tags_other)

distinct = beyond = blank_comment = on_candidates = 0
contracts_with = 0
gpt_has_gold = {}
for k, code in contracts.code.items():
    recs = {r["line"]: r for r in F.contract_lines(code)}
    n_here = 0
    for ln in labels[k]:
        distinct += 1
        r = recs.get(ln)
        if r is None:
            beyond += 1
        elif r["dense"][F.DENSE.index("is_blank")] or r["dense"][F.DENSE.index("is_comment")]:
            blank_comment += 1
        else:
            on_candidates += 1; n_here += 1
    contracts_with += n_here > 0
    if k in gpt:
        gpt_has_gold[k] = n_here > 0
acc.update(annotated_lines_distinct=distinct, beyond_end_of_file=beyond, on_blank_or_comment=blank_comment,
           on_candidate_lines=on_candidates, contracts_with_annotated_candidate_line=contracts_with,
           contracts_without=len(contracts) - contracts_with)

g_none = sum(1 for k in gpt if not gpt_has_gold[k] and not gpt[k])
acc.update(gpt_contracts=len(gpt), gpt_findings_unlocatable=unresolved,
           gpt_contracts_with_gold_or_finding=sum(1 for k in gpt if gpt_has_gold[k] or gpt[k]),
           gpt_contracts_without_gold_or_finding=g_none)
json.dump(acc, open(os.path.join(HERE, "results", "accounting.json"), "w"), indent=1)
print(json.dumps(acc, indent=1))
