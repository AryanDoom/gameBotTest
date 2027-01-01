
import sys, os, json, time
sys.path.insert(0,'nn'); sys.path.insert(0,'compression')
import numpy as np, torch, torch.nn as nn
from features import features, action_dir, dir_relative
from hamiltonian import HamiltonianTeacher
from snake_env import Game, PLAYING
from common import load_pt

dev=torch.device('cuda')

# second round, drive with the dag model itself so its own mistakes are what get labeled
def collect_self(h, cache, seed_start=3000, count=100):
    if os.path.exists(cache):
        d=np.load(cache); return d['x'], d['y']
    w1,b1,w2,b2 = load_pt(f'compression/dag_h{h}.pt')
    teacher=HamiltonianTeacher(); xs=[]; ys=[]
    # seed_start 3000 here, separate range from round 1 and from eval
    for seed in range(seed_start, seed_start+count):
        g=Game(seed); ticks=0
        while g.status==PLAYING and ticks<20000:
            x=np.asarray(features(g),dtype=np.float32)
            ys.append(dir_relative(g.direction, teacher.choose(g))); xs.append(x)
            hh=np.maximum(x@w1.T+b1,0.0); rel=int(np.argmax(hh@w2.T+b2))
            g.set_direction(action_dir(g.direction,rel)); g.step(); ticks+=1
    x=np.asarray(xs,dtype=np.float32); y=np.asarray(ys,dtype=np.int64)
    np.savez(cache,x=x,y=y)
    print('saved',cache,x.shape,flush=True)
    return x,y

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

def main():
    base=np.load('nn/dataset_v3.npz')
    d1=np.load('compression/dagger_from_h32.npz')
    xv=torch.tensor(base['val_x'],device=dev); yv=torch.tensor(base['val_y'],device=dev)
    res={}
    for h in [16,20,24]:
        sx,sy = collect_self(h, f'compression/dagger_self_h{h}.npz')
        allx=np.concatenate([base['train_x'], d1['x'], sx]); ally=np.concatenate([base['train_y'], d1['y'], sy])
        print(f'h={h} combined {allx.shape} self_frames={len(sx)}',flush=True)
        xt=torch.tensor(allx,device=dev); yt=torch.tensor(ally,device=dev)
        # two seeds per h, val acc on its own is too noisy to trust
        for s in [42,7]:
            t0=time.time(); best,bs=fit(h,xt,yt,xv,yv,seed=s)
            torch.save(bs,f'compression/dag2_h{h}_s{s}.pt')
            res[f'{h}_s{s}']={'params':17*h+h+3*h+3,'val_acc':best,'secs':round(time.time()-t0,1)}
            print(f"dag2 h={h} seed={s} val_acc={best:.4f}",flush=True)
            json.dump(res,open('compression/dag2_sweep.json','w'),indent=2)
        del xt,yt
        torch.cuda.empty_cache()
    print('DONE')

if __name__=='__main__': main()
