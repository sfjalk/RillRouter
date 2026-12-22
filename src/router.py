"""Fit on the training records; routing receives only embeddings and eligibility."""
from pathlib import Path
import numpy as np,json,hashlib,sys
from threadpoolctl import threadpool_limits
D=Path(sys.argv[1])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
meta=read(D/'meta.json');E=read(D/'encoder.json')
assert sha(D/'features.npz')==E['sha']
X=np.load(D/'features.npz');features=X['x'].astype(float);token=X['groups']
assert meta['track']=='perf'
lam=[0]
def average(v,prior):
    n=np.isfinite(v).sum(1)
    return np.where(n,np.nansum(v,axis=1)/n.clip(min=1),prior)
def decide(x,y,c,z,mask,seed):
    prior=np.nanmean(y,axis=0);fee=np.nanmean(c,0)
    assert np.isfinite(prior+fee).all()
    def route(q):
        return np.stack([np.where(mask,q-l*fee,-np.inf).argmax(1) for l in lam]).astype('uint8')
    from sklearn.cluster import KMeans
    p={}
    km=KMeans(n_clusters=120,n_init=10,random_state=seed).fit(x)
    ctr=km.cluster_centers_;ctr/=np.linalg.norm(ctr,axis=1,keepdims=True)
    qm=np.array([average(y[km.labels_==i][None],prior)[0] for i in range(len(ctr))])
    sim=z@ctr.T;ids=np.argsort(-sim,axis=1,kind='stable')[:,:8]
    w=np.exp((np.take_along_axis(sim,ids,1)-sim.max(1,keepdims=True))/.05)
    p['weighted']=route((qm[ids]*(w/w.sum(1,keepdims=True))[:,:,None]).sum(1))
    for sel in p.values():assert mask[np.arange(len(z)),sel].all()
    return p
assert not (D/'frozen.json').exists()
log=dict(script=sha(Path(__file__)),meta=sha(D/'meta.json'),encoder=sha(D/'encoder.json'),lam=lam,files={},collisions={})
with threadpool_limits(limits=2):
    for s in meta['seeds']:
        for pre in ['train','query']:
            f=D/f'{pre}{s}.npz';assert sha(f)==meta['files'][f.name]
        tr=dict(np.load(D/f'train{s}.npz'));te=dict(np.load(D/f'query{s}.npz'))
        assert set(te)=={'eligible','x'} and not np.intersect1d(tr['x'],te['x']).size
        x=features[tr['x']];z=features[te['x']];mask=te['eligible']
        p=decide(x,tr['y'],tr['c'],z,mask,s)
        log['collisions'][s]=int(np.isin(token[te['x']],token[tr['x']]).sum())
        f=D/f'fixed{s}.npz';np.savez_compressed(f,**p);log['files'][f.name]=sha(f)
        print('frozen',s,len(x),len(z),log['collisions'][s])
(D/'frozen.json').write_text(json.dumps(log,indent=2))
