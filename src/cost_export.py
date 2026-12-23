"""Attach benchmark IDs to frozen model choices. No scores or costs enter the export."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def export(root, predictions, output):
    meta = json.loads((root / "meta.json").read_text())
    assert meta["track"] == "cost" and meta["seeds"] == [42, 999, 2024, 2025, 3407]
    models = meta["models"]
    keys = json.loads((root / "keys.json").read_text())
    total = 0
    configurations = None
    with output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "dataset", "index", "model", "split", "config"])
        for seed in meta["seeds"]:
            with np.load(predictions / f"choices{seed}.npz") as frozen:
                choices = frozen["actions"]
                locked = int(frozen["locked"].item())
                grid = frozen["grid"]
            names = ["quality" if v == 0 else f"lambda-{v:g}" for v in grid]
            assert len(set(names)) == len(names) == 88 and 0 <= locked < len(grid)
            if configurations is None:
                configurations = names
            assert names == configurations
            with np.load(root / f"truth{seed}.npz") as records:
                ids = records["id"]
            with np.load(root / f"query{seed}.npz") as query:
                mask, prompts = query["eligible"], query["x"]
            assert choices.shape == (len(grid), 3738) and len(ids) == 3738
            assert mask.shape == (len(ids), 13) and len(models) == 13
            assert np.array_equal(prompts, [keys[r][3] for r in ids])
            # Two variants may share an index but have disjoint model sets.
            lookup = {(*keys[r][:3], models[j]): i for i, r in enumerate(ids)
                      for j in np.flatnonzero(mask[i])}
            assert len(lookup) == int(mask.sum())
            for config, actions in [("train-locked", choices[locked]), *zip(names, choices)]:
                for i, (r, model) in enumerate(zip(ids, actions, strict=True)):
                    dataset, split, index, _ = keys[r]
                    assert lookup[(dataset, split, index, models[model])] == i
                    writer.writerow([seed, dataset, index, models[model], split, config])
                    total += 1
    assert total == 1663410
    print("decisions", total, "sha256", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
