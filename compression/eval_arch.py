
import sys, json, time
sys.path.insert(0,'nn'); sys.path.insert(0,'compression')
import numpy as np
from common import play, load_pt, params, export_bytes
out={}
# play() uses the same 200 seeds every time, byte counts include header and biases
for h in [4,6,8,10,12,16,24,32]:
    w1,b1,w2,b2 = load_pt(f'compression/arch_h{h}.pt')
    t0=time.time(); r=play(w1,b1,w2,b2); dt=round(time.time()-t0,1)
    rec={k:v for k,v in r.items() if k!='rows'}
    rec['params']=params(w1,b1,w2,b2); rec['secs']=dt
    rec['bytes_fp32']=export_bytes(w1,b1,w2,b2,'fp32')[0]
    rec['bytes_int8']=export_bytes(w1,b1,w2,b2,'int8')[0]
    rec['bytes_int4']=export_bytes(w1,b1,w2,b2,'int4')[0]
    out[str(h)]=rec
    print(f"h={h} params={rec['params']} mean={rec['mean']:.1f} med={rec['median']:.0f} ge50={rec['ge50']:.1f}% bytes32={rec['bytes_fp32']} int8={rec['bytes_int8']} int4={rec['bytes_int4']} secs={dt}", flush=True)
    with open('compression/arch_eval.json','w') as f: json.dump(out,f,indent=2)
print('DONE')
