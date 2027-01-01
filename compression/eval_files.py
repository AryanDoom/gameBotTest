
import sys, json, os
sys.path.insert(0,'nn'); sys.path.insert(0,'compression')
import concurrent.futures as cf
from common import play, load_pt, params, export_bytes

def ev(path):
    w=load_pt(path)
    r=play(w[0],w[1],w[2],w[3])
    rec={k:v for k,v in r.items() if k!='rows'}
    rec['params']=params(*w)
    rec['bytes_int8']=export_bytes(w[0],w[1],w[2],w[3],'int8')[0]
    rec['bytes_int4']=export_bytes(w[0],w[1],w[2],w[3],'int4')[0]
    return path,rec

if __name__=='__main__':
    paths=sys.argv[1:]
    out={}
    # keep appending to dag2_eval.json instead of overwriting earlier runs
    if os.path.exists('compression/dag2_eval.json'): out=json.load(open('compression/dag2_eval.json'))
    # parallel workers, the 200-seed play() calls are the slow part
    with cf.ProcessPoolExecutor(max_workers=3) as ex:
        for path,rec in ex.map(ev,paths):
            out[path]=rec; print(path,rec,flush=True)
            json.dump(out,open('compression/dag2_eval.json','w'),indent=2)
    print('DONE')
