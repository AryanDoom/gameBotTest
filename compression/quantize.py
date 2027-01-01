
import sys, json
sys.path.insert(0,'nn'); sys.path.insert(0,'compression')
import numpy as np, zlib
from common import play, load_pt, params, quant_int8, quant_int4, quant_ternary, export_bytes

def ev(name, w1,b1,w2,b2):
    r=play(w1,b1,w2,b2)
    rec={k:v for k,v in r.items() if k!='rows'}
    print(f"{name}: mean={rec['mean']:.1f} med={rec['median']:.0f} ge50={rec['ge50']:.1f}% ge100={rec['ge100']:.1f}% wall={rec['wall']} self={rec['self']} bytes_fp32={export_bytes(w1,b1,w2,b2,'fp32')[0]} int8={export_bytes(w1,b1,w2,b2,'int8')[0]} int4={export_bytes(w1,b1,w2,b2,'int4')[0]}", flush=True)
    return rec

# biases stay fp32 here, only weights get quantized so its just the weight error showing
out={}
for h in [32]:
    w1,b1,w2,b2 = load_pt(f'compression/arch_h{h}.pt')
    out[f'h{h}_fp32']=ev(f'h{h}_fp32',w1,b1,w2,b2)
    out[f'h{h}_fp16']=ev(f'h{h}_fp16',w1.astype(np.float16).astype(np.float32),b1.astype(np.float16).astype(np.float32),w2.astype(np.float16).astype(np.float32),b2.astype(np.float16).astype(np.float32))
    q1,_=quant_int8(w1); q2,_=quant_int8(w2)
    out[f'h{h}_int8']=ev(f'h{h}_int8',q1,b1,q2,b2)
    q1,_=quant_int4(w1); q2,_=quant_int4(w2)
    out[f'h{h}_int4']=ev(f'h{h}_int4',q1,b1,q2,b2)
    q1,s1=quant_ternary(w1); q2,s2=quant_ternary(w2)
    out[f'h{h}_ternary']=ev(f'h{h}_ternary',q1,b1,q2,b2)
# entropy and zlib size on the int8 codes, rough idea of what entropy coding could save
# codebook / entropy sizing on h32 int8 weights
w1,b1,w2,b2 = load_pt('compression/arch_h32.pt')
q1,s1=quant_int8(w1); q2,s2=quant_int8(w2)
codes=np.concatenate([np.round(w1/s1).astype(np.int8).ravel(), np.round(w2/s2).astype(np.int8).ravel()])
raw=codes.tobytes()
comp=zlib.compress(raw,9)
vals,counts=np.unique(codes,return_counts=True)
ent=float(-np.sum((counts/counts.sum())*np.log2(counts/counts.sum())))
out['h32_codebook']={'distinct_int8_values':int(len(vals)), 'entropy_bits_per_weight':round(ent,3),
  'int8_raw_bytes_weights':len(raw), 'zlib_bytes_weights':len(comp)}
print('codebook:', out['h32_codebook'], flush=True)
json.dump(out, open('compression/quant_eval.json','w'), indent=2)
print('DONE')
