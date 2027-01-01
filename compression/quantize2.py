
import sys, json, zlib
sys.path.insert(0,'nn'); sys.path.insert(0,'compression')
import numpy as np
import concurrent.futures as cf
from common import play, load_pt, quant_int8, quant_int4, quant_ternary, export_bytes

def ev(args):
    name, w1,b1,w2,b2 = args
    r=play(w1,b1,w2,b2)
    rec={k:v for k,v in r.items() if k!='rows'}
    rec['bytes_fp32']=export_bytes(w1,b1,w2,b2,'fp32')[0]
    rec['bytes_fp16']=export_bytes(w1,b1,w2,b2,'fp16')[0]
    rec['bytes_int8']=export_bytes(w1,b1,w2,b2,'int8')[0]
    rec['bytes_int4']=export_bytes(w1,b1,w2,b2,'int4')[0]
    return name, rec

if __name__=='__main__':
    src = sys.argv[1] if len(sys.argv)>1 else 'compression/dag_h24.pt'
    tag = sys.argv[2] if len(sys.argv)>2 else 'dag_h24'
    w1,b1,w2,b2 = load_pt(src)
    jobs=[]
    jobs.append((f'{tag}_fp32', w1,b1,w2,b2))
    jobs.append((f'{tag}_fp16', w1.astype(np.float16).astype(np.float32), b1.astype(np.float16).astype(np.float32), w2.astype(np.float16).astype(np.float32), b2.astype(np.float16).astype(np.float32)))
    q1,_=quant_int8(w1); q2,_=quant_int8(w2); jobs.append((f'{tag}_int8', q1,b1,q2,b2))
    q1,_=quant_int4(w1); q2,_=quant_int4(w2); jobs.append((f'{tag}_int4', q1,b1,q2,b2))
    q1,_=quant_ternary(w1); q2,_=quant_ternary(w2); jobs.append((f'{tag}_ternary', q1,b1,q2,b2))
    out={}
    # each dtype needs a full 200-seed play(), pool keeps it moving
    with cf.ProcessPoolExecutor(max_workers=3) as ex:
        for name,rec in ex.map(ev,jobs):
            out[name]=rec; print(name,rec,flush=True)
    # entropy/zlib below is a rough floor if the int8 weights ever get entropy coded
    # codebook / entropy sizing
    w1s,b1s,w2s,b2s = load_pt(src)
    qq1,s1=quant_int8(w1s); qq2,s2=quant_int8(w2s)
    codes=np.concatenate([np.round(w1s/s1).astype(np.int8).ravel(), np.round(w2s/s2).astype(np.int8).ravel()])
    vals,counts=np.unique(codes,return_counts=True)
    ent=float(-np.sum((counts/counts.sum())*np.log2(counts/counts.sum())))
    out[f'{tag}_codebook']={'distinct':int(len(vals)),'entropy_bits':round(ent,3),'weights':int(codes.size),
        'zlib_bytes':len(zlib.compress(codes.tobytes(),9)), 'entropy_bytes':int(np.ceil(ent*codes.size/8))}
    print('codebook',out[f'{tag}_codebook'],flush=True)
    json.dump(out,open(f'compression/quant_{tag}.json','w'),indent=2)
    print('DONE')
