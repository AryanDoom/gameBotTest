
import sys, os, json, time
sys.path.insert(0, 'nn')
import numpy as np, torch, torch.nn as nn
dev = torch.device('cuda')
d = np.load('nn/dataset_v3.npz')
xt = torch.tensor(d['train_x'], device=dev); yt = torch.tensor(d['train_y'], device=dev)
xv = torch.tensor(d['val_x'], device=dev); yv = torch.tensor(d['val_y'], device=dev)
EPOCHS=60; BATCH=4096; LR=3e-3
def make(h):
    return nn.Sequential(nn.Linear(17,h), nn.ReLU(), nn.Linear(h,3)).to(dev)
def fit(h, seed=42, epochs=EPOCHS, xt_=None, yt_=None, init=None):
    torch.manual_seed(seed)
    m = make(h)
    if init is not None: m.load_state_dict(init)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    lossf = nn.CrossEntropyLoss()
    xtu = xt if xt_ is None else xt_; ytu = yt if yt_ is None else yt_
    n=len(xtu); best=-1; beststate=None
    for ep in range(epochs):
        m.train(); perm=torch.randperm(n, device=dev)
        for i in range(0,n,BATCH):
            idx=perm[i:i+BATCH]; opt.zero_grad()
            lossf(m(xtu[idx]), ytu[idx]).backward(); opt.step()
        # only check val every 20 epochs, cheaper and still catches the good checkpoints
        if ep==epochs-1 or (ep+1)%20==0:
            m.eval()
            with torch.no_grad():
                acc=(m(xv).argmax(1)==yv).float().mean().item()
            if acc>best: best=acc; beststate={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    return m, best, beststate
os.makedirs('compression', exist_ok=True)
results={}
# same data and epochs for every h, so hidden size is the only thing changing
for h in [4,6,8,10,12,16,24,32]:
    t0=time.time(); m,best,bs = fit(h)
    params = 17*h+h+h*3+3
    results[h]={'params':params,'val_acc':best,'secs':round(time.time()-t0,1)}
    torch.save(bs, f'compression/arch_h{h}.pt')
    print(f'h={h} params={params} val_acc={best:.4f} secs={results[h]["secs"]}', flush=True)
json.dump(results, open('compression/arch_sweep.json','w'), indent=2)
print('DONE')
