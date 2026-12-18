"""Robustness: localisation (any vulnerability) per data source, from results/per_contract.csv. Data streamed again."""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lineloc import data

contracts = data.load()[0]
src = contracts.source.reset_index(drop=True)
A = pd.read_csv(os.path.join(HERE, "results", "per_contract.csv"))
A["source"] = src.loc[A.contract].values
A = A[(A.cls == "any") & A.method.isin(["LineRank", "Keyword rules", "line tokens only", "w/o structural features", "Random ranking"])]
out = A.groupby(["source", "method"]).agg(contracts=("contract", "size"), top1=("top1", "mean"), top5=("top5", "mean"),
                                           rr=("rr", "mean")).reset_index()
out.to_csv(os.path.join(HERE, "results", "by_source.csv"), index=False)
print(out.round(3).to_string())
