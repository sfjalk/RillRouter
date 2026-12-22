"""Offline encoding with pinned local MiniLM, one row per distinct prompt."""
import sys,os,json,hashlib
from pathlib import Path
import numpy as np
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',TRANSFORMERS_OFFLINE='1')
import torch
from transformers import AutoTokenizer,AutoModel
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
D,M=map(Path,sys.argv[1:3]);p=D/'texts.json'
assert not (D/'encoder.json').exists()
assert sha(p)==json.loads((D/'meta.json').read_text())['files'][p.name]
assert sha(M/'model.safetensors')=='53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'
torch.set_num_threads(4)
tok=AutoTokenizer.from_pretrained(M,local_files_only=True)
model=AutoModel.from_pretrained(M,local_files_only=True).eval()
texts=json.loads(p.read_text());print('encoding',len(texts))
ids=[];lens=[];codes={}
for i in range(0,len(texts),100):
    for row in tok(texts[i:i+100],truncation=False,verbose=False)['input_ids']:
        lens.append(len(row));ids.append(row[:255]+row[-1:] if len(row)>256 else row)
groups=np.array([codes.setdefault(tuple(v),len(codes)) for v in ids])
print('truncated',sum(n>256 for n in lens),'max',max(lens))
order=np.argsort(lens,kind='stable');x=np.zeros((len(texts),384),np.float32)
with torch.inference_mode():
    for i in range(0,len(order),32):
        ix=order[i:i+32]
        b=tok.pad([{'input_ids':ids[j]} for j in ix],padding=True,return_tensors='pt')
        h=model(**b).last_hidden_state
        z=torch.nn.functional.normalize((h*b['attention_mask'][:,:,None]).sum(1),dim=1)
        x[ix]=z.numpy()
        if i%2048==0:print(i,len(order))
assert np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5)
np.savez(D/'features.npz',x=x,lens=lens,groups=groups)
(D/'encoder.json').write_text(json.dumps(dict(model={f.name:sha(f) for f in M.iterdir() if f.is_file()},script=sha(Path(__file__)),sha=sha(D/'features.npz'),truncated=sum(n>256 for n in lens),total=len(x)),indent=2))
