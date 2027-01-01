
import sys, os, json, time
sys.path.insert(0,'nn'); sys.path.insert(0,'compression')
import numpy as np, torch, torch.nn as nn
from features import features, action_dir, dir_relative
from hamiltonian import HamiltonianTeacher
from snake_env import Game, PLAYING
from common import load_pt

dev=torch.device('cuda')
CACHE='compression/dagger_from_h32.npz'
# dagger: student drives the game, teacher just labels the states the student gets into
def collect():
    if os.path.exists(CACHE):
        d=np.load(CACHE); return d['x'], d['y']
    w1,b1,w2,b2 = load_pt('nn/model.pt')
    teacher=HamiltonianTeacher(); xs=[]; ys=[]
    t0=time.time()
    # seeds 2000+ on purpose, keeps this out of the 0-199 eval set
    for seed in range(2000,2100):
        g=Game(seed); ticks=0
        while g.status==PLAYING and ticks<20000:
            x=np.asarray(features(g),dtype=np.float32)
            dteach=teacher.choose(g)
            xs.append(x); ys.append(dir_relative(g.direction,dteach))
            h=np.maximum(x@w1.T+b1,0.0); rel=int(np.argmax(h@w2.T+b2))
            g.set_direction(action_dir(g.direction,rel)); g.step(); ticks+=1
        if seed%20==0: print('dagger seed',seed,'frames',len(xs),'secs',round(time.time()-t0,1),flush=True)
    x=np.asarray(xs,dtype=np.float32); y=np.asarray(ys,dtype=np.int64)
    np.savez(CACHE,x=x,y=y)
    print('saved',x.shape,flush=True)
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
    # base dataset plus dagger states, labels are all from the teacher
    dx,dy = collect()
    base=np.load('nn/dataset_v3.npz')
    allx=np.concatenate([base['train_x'],dx]); ally=np.concatenate([base['train_y'],dy])
    print('combined',allx.shape,flush=True)
    xt=torch.tensor(allx,device=dev); yt=torch.tensor(ally,device=dev)
    xv=torch.tensor(base['val_x'],device=dev); yv=torch.tensor(base['val_y'],device=dev)
    res={}
    for h in [8,12,16,20,24,28]:
        t0=time.time(); best,bs=fit(h,xt,yt,xv,yv)
        torch.save(bs,f'compression/dag_h{h}.pt')
        res[str(h)]={'params':17*h+h+3*h+3,'val_acc':best,'secs':round(time.time()-t0,1)}
        print(f"dag h={h} val_acc={best:.4f} secs={res[str(h)]['secs']}",flush=True)
        json.dump(res,open('compression/dag_sweep.json','w'),indent=2)
    print('DONE')

if __name__=='__main__': main()
