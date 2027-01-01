
import sys, json, time, glob
sys.path.insert(0,'nn'); sys.path.insert(0,'compression')
import numpy as np
from common import play, load_pt, params, export_bytes

def eval_file(path, label, out, outpath):
    w1,b1,w2,b2 = load_pt(path)
    t0=time.time(); r=play(w1,b1,w2,b2); dt=round(time.time()-t0,1)
    rec={k:v for k,v in r.items() if k!='rows'}
    rec['params']=params(w1,b1,w2,b2); rec['secs']=dt
    rec['bytes_fp32']=export_bytes(w1,b1,w2,b2,'fp32')[0]
    rec['bytes_fp16']=export_bytes(w1,b1,w2,b2,'fp16')[0]
    rec['bytes_int8']=export_bytes(w1,b1,w2,b2,'int8')[0]
    rec['bytes_int4']=export_bytes(w1,b1,w2,b2,'int4')[0]
    out[label]=rec
    print(f"{label}: params={rec['params']} mean={rec['mean']:.1f} med={rec['median']:.0f} ge50={rec['ge50']:.1f}% ge100={rec['ge100']:.1f}% int8={rec['bytes_int8']}B int4={rec['bytes_int4']}B secs={dt}", flush=True)
    # dump after each file so partial results arent lost if the run gets killed
    json.dump(out, open(outpath,'w'), indent=2)
    return rec

if __name__=='__main__':
    out={}
    for p in sorted(glob.glob('compression/dag_h*.pt')):
        label=p.split('\\')[-1].replace('.pt','')
        eval_file(p,label,out,'compression/dag_eval.json')
    print('DONE')
