
import sys, json
sys.path.insert(0,'nn'); sys.path.insert(0,'compression')
import numpy as np
import concurrent.futures as cf
from common import play, load_pt

# one scale per output row, costs more bytes but each row uses its own range
def quant_per_out_channel_int8(w):
    # scale per output row
    s=np.max(np.abs(w),axis=1,keepdims=True)/127.0
    s[s==0]=1.0
    q=np.clip(np.round(w/s),-127,127)
    return (q*s).astype(np.float32)
def quant_per_out_channel_int4(w):
    s=np.max(np.abs(w),axis=1,keepdims=True)/7.0
    s[s==0]=1.0
    q=np.clip(np.round(w/s),-7,7)
    return (q*s).astype(np.float32)

def ev(args):
    name,w1,b1,w2,b2=args
    r=play(w1,b1,w2,b2)
    rec={k:v for k,v in r.items() if k!='rows'}
    # bytes: per-row scales fp32 (h + 3) = 35*4=140B for h32; weights 1B or 0.5B; biases fp16 70B; header 2B
    return name,rec

if __name__=='__main__':
    w1,b1,w2,b2=load_pt('nn/model.pt')
    jobs=[
        ('orig_int8_perchannel', quant_per_out_channel_int8(w1), b1, quant_per_out_channel_int8(w2), b2),
        ('orig_int4_perchannel', quant_per_out_channel_int4(w1), b1, quant_per_out_channel_int4(w2), b2),
    ]
    out={}
    if __import__('os').path.exists('compression/quant_perchannel.json'):
        out=json.load(open('compression/quant_perchannel.json'))
    # 2 workers is enough, play() mostly burns cpu
    with cf.ProcessPoolExecutor(max_workers=2) as ex:
        for name,rec in ex.map(ev,jobs):
            out[name]=rec; print(name,rec,flush=True)
    # byte accounting
    h=32
    out['bytes']={
      'int8_perchannel_total': 2 + 640*1 + (32+3)*4 + 35*2,
      'int4_perchannel_total': 2 + 640//2 + (32+3)*4 + 35*2,
      'fp16_total': 2 + 675*2,
    }
    print(out['bytes'],flush=True)
    json.dump(out,open('compression/quant_perchannel.json','w'),indent=2)
    print('DONE')
