
import sys, json
sys.path.insert(0,'nn'); sys.path.insert(0,'compression')
import numpy as np
import concurrent.futures as cf
from common import play, load_pt

def lowrank(w, r):
    U,S,Vt=np.linalg.svd(w)
    return (U[:,:r]*S[:r])@Vt[:r,:]

def ev(args):
    name,w1,b1,w2,b2=args
    r=play(w1,b1,w2,b2)
    return name,{k:v for k,v in r.items() if k!='rows'}

if __name__=='__main__':
    w1,b1,w2,b2=load_pt('nn/model.pt')
    jobs=[]
    for r in [16,8,4]:
        jobs.append((f'lowrank_w1_r{r}', lowrank(w1,r).astype(np.float32), b1, w2, b2))
    out={}
    with cf.ProcessPoolExecutor(max_workers=3) as ex:
        for name,rec in ex.map(ev,jobs):
            out[name]=rec; print(name,rec,flush=True)
    json.dump(out,open('compression/lowrank.json','w'),indent=2)
    print('DONE')
