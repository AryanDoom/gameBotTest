
import sys, os, json, time
sys.path.insert(0,'nn'); sys.path.insert(0,'compression')
import numpy as np, torch, torch.nn as nn

dev=torch.device('cuda')
def fit(h, xt, yt, xv, yv, seed=42, epochs=60):
    torch.manual_seed(seed)
    m=nn.Sequential(nn.Linear(17,h),nn.ReLU(),nn.Linear(h,3)).to(dev)
    opt=torch.optim.Adam(m.parameters(),lr=3e-3); lossf=nn.CrossEntropyLoss()
    n=len(xt); best=-1; bs=None
    for ep in range(epochs):
        m.train(); perm=torch.randperm(n,device=dev)
        for i in range(0,n,4096):
            idx=perm[i:i+4096]; opt.zero_grad(); lossf(m(xt[idx]),yt[idx]).backward(); opt.step()
        if ep==epochs-1 or (ep+1)%20==0:
            m.eval()
            with torch.no_grad(): acc=(m(xv).argmax(1)==yv).float().mean().item()
            if acc>best: best=acc; bs={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    return best,bs

if __name__=='__main__':
    base=np.load('nn/dataset_v3.npz'); d1=np.load('compression/dagger_from_h32.npz')
    allx=np.concatenate([base['train_x'], d1['x']]); ally=np.concatenate([base['train_y'], d1['y']])
    print('data',allx.shape,flush=True)
    xt=torch.tensor(allx,device=dev); yt=torch.tensor(ally,device=dev)
    xv=torch.tensor(base['val_x'],device=dev); yv=torch.tensor(base['val_y'],device=dev)
    res={}
    if os.path.exists('compression/dag1_multiseed.json'): res=json.load(open('compression/dag1_multiseed.json'))
    # same data every run, only the seed changes
    for h in [20,24,28,32]:
        # 3 seeds per h to see the spread, not just the best val acc
        for s in [1,2,3]:
            outp=f'compression/dag1_h{h}_s{s}.pt'
            # skip finished ones, this loop gets restarted a lot
            if os.path.exists(outp): print('skip',outp,flush=True); continue
            t0=time.time(); best,bs=fit(h,xt,yt,xv,yv,seed=s)
            torch.save(bs,outp)
            res[f'{h}_s{s}']={'params':17*h+h+3*h+3,'val_acc':best,'secs':round(time.time()-t0,1)}
            print(f'dag1 h={h} seed={s} val={best:.4f} saved',flush=True)
            json.dump(res,open('compression/dag1_multiseed.json','w'),indent=2)
    print('DONE')
