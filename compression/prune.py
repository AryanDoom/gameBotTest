
import sys, json, time, copy
sys.path.insert(0,'nn'); sys.path.insert(0,'compression')
import numpy as np, torch, torch.nn as nn
from common import play, load_pt, params, quant_int8, quant_int4, quant_ternary, export_bytes

# unstructured magnitude pruning on h32 reference (post-hoc, no retrain) + sparsity bytes via CSR-ish encoding
# CSR estimate: nnz values (1B int8 or 4B fp32) + nnz indices. Indices: for w1 (h x 17) index < 2 bytes; use 2B/index + row ptrs negligible.
# magnitude pruning, zero the smallest frac by threshold, no retrain after
def prune_weights(w, frac):
    if frac<=0: return w.copy(), 0.0
    thr=np.quantile(np.abs(w), frac)
    mask=np.abs(w)>=thr
    return (w*mask).astype(np.float32), float(mask.mean())
def csr_bytes(w1,w2, val_bytes=1):
    nnz=int(np.count_nonzero(w1)+np.count_nonzero(w2))
    idx_bytes=2  # uint16 index per nonzero
    return 2 + nnz*(val_bytes+idx_bytes) + 35*2  # header + fp16 biases approx (32+3)

w1,b1,w2,b2 = load_pt('compression/arch_h32.pt')
out={}
# post-hoc on h32 only, biases untouched so the drop is just from pruning
for frac in [0.3,0.5,0.7,0.85,0.9]:
    pw1,_=prune_weights(w1,frac); pw2,_=prune_weights(w2,frac)
    r=play(pw1,b1,pw2,b2)
    rec={k:v for k,v in r.items() if k!='rows'}
    rec['frac_pruned']=frac; rec['nnz']=int(np.count_nonzero(pw1)+np.count_nonzero(pw2))
    rec['bytes_dense_int8']=export_bytes(pw1,b1,pw2,b2,'int8')[0]
    rec['bytes_csr_int8']=csr_bytes(pw1,pw2,1)
    rec['bytes_csr_fp32']=csr_bytes(pw1,pw2,4)
    out[str(frac)]=rec
    print(f"prune={frac} nnz={rec['nnz']} mean={rec['mean']:.1f} ge50={rec['ge50']:.1f}% csr_int8={rec['bytes_csr_int8']}B dense_int8={rec['bytes_dense_int8']}B", flush=True)
    json.dump(out, open('compression/prune_eval.json','w'), indent=2)
print('DONE')
