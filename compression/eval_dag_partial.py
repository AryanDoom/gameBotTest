
import sys
sys.path.insert(0,'nn'); sys.path.insert(0,'compression')
import concurrent.futures as cf
from common import play, load_pt

def ev(h):
    w=load_pt(f'compression/dag_h{h}.pt')
    r=play(w[0],w[1],w[2],w[3])
    return h, {k:v for k,v in r.items() if k!='rows'}

if __name__=='__main__':
    # play() is slow pure python, pool runs the two evals in parallel
    with cf.ProcessPoolExecutor(max_workers=3) as ex:
        for h,rec in ex.map(ev,[12,16]):
            print(h,rec,flush=True)
    print('DONE')
