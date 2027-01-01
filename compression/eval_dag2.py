
import sys
sys.path.insert(0,'nn'); sys.path.insert(0,'compression')
import concurrent.futures as cf, json, os
from common import play, load_pt, params, export_bytes

def ev(h):
    w=load_pt(f'compression/dag_h{h}.pt')
    r=play(w[0],w[1],w[2],w[3])
    rec={k:v for k,v in r.items() if k!='rows'}
    rec['params']=params(*w)
    rec['bytes_int8']=export_bytes(w[0],w[1],w[2],w[3],'int8')[0]
    rec['bytes_int4']=export_bytes(w[0],w[1],w[2],w[3],'int4')[0]
    return h,rec

if __name__=='__main__':
    hs=[int(x) for x in sys.argv[1:]] or [20,24,28]
    out={}
    # resume from whats already there, only the missing h values get added
    if os.path.exists('compression/dag_eval.json'):
        out=json.load(open('compression/dag_eval.json'))
    # pool because each 200-seed eval takes a while on its own
    with cf.ProcessPoolExecutor(max_workers=3) as ex:
        for h,rec in ex.map(ev,hs):
            out[str(h)]=rec
            print(h,rec,flush=True)
            json.dump(out,open('compression/dag_eval.json','w'),indent=2)
    print('DONE')
