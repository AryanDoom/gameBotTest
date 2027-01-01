
import sys, os, json, time
sys.path.insert(0,'nn'); sys.path.insert(0,'compression')
import numpy as np, torch, torch.nn as nn
from common import load_pt

dev=torch.device('cuda')
# structured pruning: iterative neuron removal by importance (||w1_row|| * ||w2_col||), fine-tune after each step.
# Targets: 32 -> 28 -> 24 -> 20 -> 16 -> 12, evaluating survival after each.
def importance(w1,w2):
    return np.linalg.norm(w1,axis=1)*np.linalg.norm(w2,axis=0)
def prune_to(w1,b1,w2,b2, target_h):
    imp=importance(w1,w2)
    keep=np.argsort(-imp)[:target_h]
    # sort keep so neuron order stays put, easier to compare weights after pruning
    keep=np.sort(keep)
    return w1[keep].copy(), b1[keep].copy(), w2[:,keep].copy(), b2.copy(), keep

def fit(h, xt, yt, xv, yv, init_weights=None, seed=42, epochs=25, lr=1e-3):
    torch.manual_seed(seed)
    m=nn.Sequential(nn.Linear(17,h),nn.ReLU(),nn.Linear(h,3)).to(dev)
    if init_weights is not None:
        w1,b1,w2,b2=init_weights
        with torch.no_grad():
            m[0].weight.copy_(torch.tensor(w1,device=dev)); m[0].bias.copy_(torch.tensor(b1,device=dev))
            m[2].weight.copy_(torch.tensor(w2,device=dev)); m[2].bias.copy_(torch.tensor(b2,device=dev))
    opt=torch.optim.Adam(m.parameters(),lr=lr); lossf=nn.CrossEntropyLoss()
    n=len(xt); best=-1; bs=None
    for ep in range(epochs):
        m.train(); perm=torch.randperm(n,device=dev)
        for i in range(0,n,4096):
            idx=perm[i:i+4096]; opt.zero_grad(); lossf(m(xt[idx]),yt[idx]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): acc=(m(xv).argmax(1)==yv).float().mean().item()
        if acc>best: best=acc; bs={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    return best,bs

if __name__=='__main__':
    base=np.load('nn/dataset_v3.npz'); d1=np.load('compression/dagger_from_h32.npz')
    allx=np.concatenate([base['train_x'], d1['x']]); ally=np.concatenate([base['train_y'], d1['y']])
    xt=torch.tensor(allx,device=dev); yt=torch.tensor(ally,device=dev)
    xv=torch.tensor(base['val_x'],device=dev); yv=torch.tensor(base['val_y'],device=dev)
    w1,b1,w2,b2 = load_pt('nn/model.pt')
    res={}
    cur=(w1,b1,w2,b2)
    for target in [28,24,20,16,12,10,8]:
        pw1,pb1,pw2,pb2,keep = prune_to(cur[0],cur[1],cur[2],cur[3], target)
        t0=time.time()
        best,bs = fit(target, xt, yt, xv, yv, init_weights=(pw1,pb1,pw2,pb2), epochs=25)
        torch.save(bs, f'compression/prune_h{target}.pt')
        res[str(target)]={'params':17*target+target+3*target+3,'val_acc':best,'secs':round(time.time()-t0,1)}
        print(f'pruned h={target} val={best:.4f} secs={res[str(target)]["secs"]}',flush=True)
        json.dump(res,open('compression/prune_sweep.json','w'),indent=2)
        # next step prunes from these fine-tuned weights, iterative not one-shot
        cur=(bs['0.weight'].numpy().astype(np.float32), bs['0.bias'].numpy().astype(np.float32),
             bs['2.weight'].numpy().astype(np.float32), bs['2.bias'].numpy().astype(np.float32))
    print('DONE')
