"""Usage: python prepare.py UPSTREAM BUNDLE WORK [cost|perf]. No modified benchmark files."""
import json,sys,tarfile,hashlib,subprocess,tempfile,shutil,collections,os,gc
from pathlib import Path
import numpy as np
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
B,raw,O=map(lambda x:Path(x).resolve(),sys.argv[1:4])
tracks=sys.argv[4:] or ['cost','perf'];O.mkdir(exist_ok=True,parents=True)
assert sha(raw)=='b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1'
commit='811df08b1b37646064eeb8cb6acfd498bf99885a'
bench=O/'upstream';bench.mkdir(exist_ok=True)
for fn in ['baselines/__init__.py','baselines/data_loader.py','baselines/schema.py','baselines/aggregators.py','baselines/adaptors/common.py','baselines/AvengersPro/simple_cluster_router.py','config/baseline_config_performance_cost.yaml','config/baseline_config.yaml']:
    p=bench/fn;p.parent.mkdir(exist_ok=True,parents=True)
    data=subprocess.check_output(['git','-C',B,'show',commit+':'+fn])
    if not p.exists():p.write_bytes(data)
    assert p.read_bytes()==data
sys.path.insert(0,str(bench))
from baselines import BaselineDataLoader
from loguru import logger
logger.remove();logger.add(sys.stderr,level='ERROR')
seeds=[42,999,2024,2025,3407]
def work(name,loader,root):
    D=O/name;D.mkdir(exist_ok=True);assert not (D/'meta.json').exists()
    ms=loader.filters['models'];ds=loader.filters['datasets'];loader.results_dir=root
    records=[];groups={};texts={};unique=set()
    for r in loader.load_records_iter():
        r.prediction=r.raw_output=r.origin_query=r.ground_truth=None
        r.prompt=sys.intern(r.prompt)
        key=(r.dataset_id,r.split,r.record_index);m=ms.index(r.model_name)
        assert (key,m) not in unique
        unique.add((key,m));pid=texts.setdefault(r.prompt,len(texts))
        groups.setdefault((*key,pid),{})[m]=(r.score,r.cost)
        records.append(r)
    print(name,'records',len(records),'variants',len(groups),'texts',len(texts),'coverage',collections.Counter(len(v) for v in groups.values()))
    assert set(ds)=={r.dataset_id for r in records} and set(ms)=={r.model_name for r in records}
    keys=sorted(groups);ids=[k[:3] for k in keys];nprompt=len(keys)
    dup=sorted(k for k,n in collections.Counter(ids).items() if n>1)
    print('duplicated IDs',len(dup),dup[:6])
    pid=np.array([k[3] for k in keys]);src=np.array([ds.index(k[0]) for k in keys])
    Y=np.full((len(keys),len(ms)),np.nan);C=Y.copy()
    for i,k in enumerate(keys):
        for m,(q,c) in groups[k].items():Y[i,m]=q;C[i,m]=c
    assert np.array_equal(np.isfinite(Y),np.isfinite(C)) and np.isfinite(Y).sum()==len(records)
    assert np.nanmin(Y)>=0 and np.nanmax(Y)<=1
    print('negative costs',int((C<0).sum()))
    if name=='cost':assert len(records)==161520 and nprompt==12448 and len(dup)==2
    meta=dict(track=name,commit=commit,models=ms,datasets=ds,n_records=len(records),variants=nprompt,unique_keys=len(set(ids)),duplicate_ids=dup,seeds=seeds,splits={},files={})
    for s in seeds:
        tr,te=loader.split_by_dataset_then_prompt(records,train_ratio=.7,random_seed=s,ood_datasets=[])
        a={(r.dataset_id,texts[r.prompt]) for r in tr};h={(r.dataset_id,texts[r.prompt]) for r in te}
        assert a.isdisjoint(h) and len(te)+len(tr)==len(records)
        test=np.array([i for i,k in enumerate(keys) if (k[0],k[3]) in h],int)
        tkeys={ids[i] for i in test}
        train=np.array([i for i,k in enumerate(keys) if ids[i] not in tkeys],int)
        # Remove any exact cross-source duplicates on training side only.
        cross=np.isin(pid[train],pid[test]);train=train[~cross]
        assert set(pid[train]).isdisjoint(pid[test]) and set(src[train])==set(src[test])==set(range(len(ds)))
        assert sum(len(groups[keys[i]]) for i in test)==len(te)
        ex=len(keys)-len(test)-len(train)
        if name=='cost':assert len(test)==3738 and ex==[2,0,1,2,0][seeds.index(s)]
        meta['splits'][s]=dict(train=len(train),test=len(test),test_prompts=len(h),quarantine=ex,cross_source=int(cross.sum()),test_ids=len(tkeys),n_by_task=collections.Counter(ids[i][0] for i in test))
        print(s,meta['splits'][s])
        np.savez(D/f'train{s}.npz',x=pid[train],y=Y[train],c=C[train],id=train,source=src[train])
        np.savez(D/f'query{s}.npz',x=pid[test],eligible=np.isfinite(Y[test]))
        np.savez(D/f'truth{s}.npz',id=test,source=src[test],y=Y[test],c=C[test])
    (D/'keys.json').write_text(json.dumps(keys))
    (D/'texts.json').write_text(json.dumps(list(texts),ensure_ascii=False))
    meta['files']={p.name:sha(p) for p in D.iterdir() if p.is_file()}
    (D/'meta.json').write_text(json.dumps(meta,indent=2))
loaders={n:BaselineDataLoader(config_path=str(bench/'config'/('baseline_config_performance_cost.yaml' if n=='cost' else 'baseline_config.yaml'))) for n in tracks}
wanted=set(d for l in loaders.values() for d in l.filters['datasets'])
with tempfile.TemporaryDirectory(dir=O) as tmp:
    root=Path(tmp)
    with tarfile.open(raw,'r|gz') as tar:
        for f in tar:
            v=Path(f.name).parts
            if f.isfile() and len(v)>=4 and v[0]=='bench-release' and v[1] in wanted and '..' not in v and f.name.endswith('.json'):
                p=root.joinpath(*v[1:]);p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as out:shutil.copyfileobj(tar.extractfile(f),out)
    print('extracted',len(list(root.rglob('*.json'))))
    for n in tracks:work(n,loaders[n],root);gc.collect()
