"""Read previously frozen model indices and the original held-out keys."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np

root, dest = map(Path, sys.argv[1:])
def read(name):
    return json.loads((root/name).read_text())
def digest(name):
    return hashlib.sha256((root/name).read_bytes()).hexdigest()
meta, frozen = read("meta.json"), read("frozen.json")
assert meta["track"] == "perf" and frozen["lam"] == [0]
assert digest("meta.json") == frozen["meta"]
assert digest("keys.json") == meta["files"]["keys.json"]
keys = read("keys.json")
counts = []
with dest.open("x", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["seed","dataset","index","model","split"])
    for s in meta["seeds"]:
        preds, heldout, inputs = f"fixed{s}.npz", f"truth{s}.npz", f"query{s}.npz"
        assert digest(preds) == frozen["files"][preds]
        ids = np.load(root/heldout)["id"]
        sel = np.load(root/preds)["weighted"]
        q = np.load(root/inputs)
        assert sel.shape == (1,len(ids))
        assert len(ids) == meta["splits"][str(s)]["test"]
        seen = set()
        for pos,i in enumerate(ids):
            ds,split,index,pid = keys[i]
            assert (ds,split,index) not in seen and pid == q["x"][pos]
            seen.add((ds,split,index))
            j = sel[0,pos]
            assert q["eligible"][pos,j]
            writer.writerow([s,ds,index,meta["models"][j],split])
        counts.append(len(seen))
assert counts == [3450,3450,3450,3448,3449]
print(counts, sum(counts))
