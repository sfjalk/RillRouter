"""RillRouter-C. Fit from training outcomes and route eligible models using prompt features."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

PENALTIES = np.r_[0., .1, np.arange(.125, 8.125, .125), np.arange(8.5, 16.5, .5),
                  32., 64., 128., 256., 512., 1024.]
SELECTED = {42: 1.75, 999: 1.75, 2024: 1.875, 2025: 1.875, 3407: 1.875}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_quality(x, z, y):
    """Use cosine neighbors of normalized embeddings. Ignore unavailable models."""
    prior = np.nanmean(y, axis=0)
    blocks = []
    for start in range(0, len(z), 128):
        scores = z[start:start + 128] @ x.T
        neighbors = np.argsort(-scores, axis=1, kind="stable")[:, :320]
        values = y[neighbors]
        counts = np.isfinite(values).sum(axis=1)
        avg = np.nansum(values, axis=1) / counts.clip(min=1)
        blocks.append(np.where(counts, avg, prior))
    return np.vstack(blocks)


def cost_estimates(x, z, lengths, query_lengths, source, cost, seed):
    """Infer task from prompt features, then shrink cost residuals toward the task mean."""
    train = np.column_stack([x, .15 * (lengths - lengths.mean())])
    query = np.column_stack([z, .15 * (query_lengths - lengths.mean())])
    clf = LinearSVC(C=1, dual=True, max_iter=5000, class_weight="balanced", random_state=seed)
    task = clf.fit(train, source).predict(query)
    global_mean = np.nanmean(cost, axis=0)
    estimate = np.empty((len(query), cost.shape[1]), dtype=float)
    for label in np.unique(task):
        fit, test = source == label, task == label
        observed = cost[fit]
        base = (np.nansum(observed, axis=0) + 10 * global_mean) / (np.isfinite(observed).sum(0) + 10)
        target = np.nan_to_num(observed / base.clip(min=1e-9) - 1, nan=0).clip(-1, 12)
        reg = Ridge(alpha=12., solver="cholesky")
        delta = reg.fit(train[fit], target).predict(query[test])
        estimate[test] = base * (.5 + .5 * (1 + delta).clip(.15, 6))
    return task, estimate


def choose(quality, source, task, cost, eligible):
    counts = np.bincount(source, minlength=10)
    assert len(counts) == 10 and counts.min() > 0
    weight = len(source) / (10 * counts[task])
    value = quality * weight[:, None]
    assert np.isfinite(value).all() and np.isfinite(cost).all() and eligible.any(axis=1).all()
    actions = np.empty((len(PENALTIES), len(task)), dtype=np.uint8)
    for i, penalty in enumerate(PENALTIES):
        actions[i] = np.where(eligible, value - penalty * cost, -np.inf).argmax(axis=1)
    assert eligible[np.arange(len(task)), actions].all()
    return actions


def route(train, query, vectors, lengths, seed):
    assert set(query) == {"x", "eligible"}
    a, b = train["x"], query["x"]
    x, z = vectors[a], vectors[b]
    quality = local_quality(x, z, train["y"])
    task, cost = cost_estimates(x, z, lengths[a], lengths[b], train["source"], train["c"], seed)
    return choose(quality, train["source"], task, cost, query["eligible"])


def select_penalty(train, keys, vectors, lengths, seed, reference):
    """Repeat the four training folds used for the train-locked operating point."""
    source = train["source"]
    first = {}
    groups = np.array([first.setdefault(tuple(keys[r][:3]), i) for i, r in enumerate(train["id"])])
    selected = np.empty((len(PENALTIES), len(source)), dtype=np.uint8)
    visits = np.zeros(len(source), dtype=int)
    folds = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    for fit, dev in folds.split(train["x"], source, groups):
        assert not np.intersect1d(groups[fit], groups[dev]).size
        sub = {k: v[fit] for k, v in train.items()}
        query = {"x": train["x"][dev], "eligible": np.isfinite(train["y"][dev])}
        selected[:, dev] = route(sub, query, vectors, lengths, seed)
        visits[dev] += 1
    assert (visits == 1).all()
    idx = np.arange(len(source))
    y, cost = train["y"][idx, selected], train["c"][idx, selected]
    score = 100 * np.mean([y[:, source == j].mean(-1) for j in range(10)], axis=0)
    ratio = cost.sum(-1) / np.nansum(train["c"][:, reference])
    candidates = np.flatnonzero(ratio <= .48)
    if len(candidates):
        return min(candidates, key=lambda k: (-score[k], ratio[k], k))
    return ratio.argmin()


def run(root, out, reselect):
    meta = json.loads((root / "meta.json").read_text())
    assert meta["track"] == "cost" and meta["seeds"] == list(SELECTED)
    assert sha(root / "keys.json") == meta["files"]["keys.json"]
    assert sha(root / "features.npz") == json.loads((root / "encoder.json").read_text())["sha"]
    keys = json.loads((root / "keys.json").read_text())
    with np.load(root / "features.npz") as features:
        vectors = features["x"].astype(float)
        lengths = np.log1p(features["lens"])
    out.mkdir(parents=True, exist_ok=False)
    for seed in meta["seeds"]:
        train_file, query_file = root / f"train{seed}.npz", root / f"query{seed}.npz"
        for file in (train_file, query_file):
            assert sha(file) == meta["files"][file.name]
        with np.load(train_file) as f:
            train = dict(f)
        with np.load(query_file) as f:
            query = dict(f)
        assert not np.intersect1d(train["x"], query["x"]).size
        locked = int(np.flatnonzero(PENALTIES == SELECTED[seed]).item())
        if reselect:
            measured = select_penalty(train, keys, vectors, lengths, seed, meta["models"].index("gpt-5"))
            assert measured == locked, (seed, PENALTIES[measured], SELECTED[seed])
        actions = route(train, query, vectors, lengths, seed)
        np.savez_compressed(out / f"choices{seed}.npz", actions=actions, locked=locked, grid=PENALTIES)
        print(seed, actions.shape, "training selection", SELECTED[seed])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reselect", action="store_true", help="verify the stored training-fold selection")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.root, args.out, args.reselect)
