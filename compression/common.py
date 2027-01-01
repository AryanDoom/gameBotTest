
import sys, os, json, struct, zlib, math
sys.path.insert(0, 'nn')
import numpy as np
from features import action_dir, features
from snake_env import Game, PLAYING

# 200 seeds by default so every model gets scored on the same games
def play(w1,b1,w2,b2, seeds=range(200), max_ticks=20000):
    rows=[]
    for seed in seeds:
        g=Game(seed); ticks=0; status='Timeout'
        while g.status==PLAYING and ticks<max_ticks:
            x=np.asarray(features(g),dtype=np.float32)
            h=np.maximum(x@w1.T+b1,0.0)
            rel=int(np.argmax(h@w2.T+b2))
            g.set_direction(action_dir(g.direction,rel))
            r=g.step(); ticks+=1
            if r=='HitWall': status='HitWall'
            elif r=='HitSelf': status='HitSelf'
            elif r=='ClearedBoard': status='Won'
        rows.append((seed,g.score,ticks,status))
    scores=np.array([r[1] for r in rows])
    return {
        'mean': float(scores.mean()), 'median': float(np.median(scores)),
        'ge50': float((scores>=50).mean()*100), 'ge100': float((scores>=100).mean()*100),
        'ge200': float((scores>=200).mean()*100),
        'wall': sum(1 for r in rows if r[3]=='HitWall'), 'self': sum(1 for r in rows if r[3]=='HitSelf'),
        'timeout': sum(1 for r in rows if r[3]=='Timeout'), 'won': sum(1 for r in rows if r[3]=='Won'),
        'rows': rows,
    }
def load_pt(path):
    import torch
    s=torch.load(path,map_location='cpu')
    w1=s['0.weight'].numpy().astype(np.float32); b1=s['0.bias'].numpy().astype(np.float32)
    w2=s['2.weight'].numpy().astype(np.float32); b2=s['2.bias'].numpy().astype(np.float32)
    return w1,b1,w2,b2
def params(w1,b1,w2,b2): return int(w1.size+b1.size+w2.size+b2.size)
def export_bytes(w1,b1,w2,b2, mode, extra=None):
    # returns actual byte length of a concrete on-disk encoding (header: h as uint16). Biases fp16 in quant modes.
    h=w1.shape[0]
    hdr=struct.pack('<H',h)
    if mode=='fp32':
        return len(hdr)+ (w1.size+b1.size+w2.size+b2.size)*4, None
    if mode=='fp16':
        return len(hdr)+ (w1.size+b1.size+w2.size+b2.size)*2, None
    if mode=='int8':
        # per-tensor scale fp32 for w1,w2 (2 scales=8B) + int8 weights + fp16 biases
        return len(hdr)+8+w1.size+w2.size+(b1.size+b2.size)*2, None
    if mode=='int4':
        n=w1.size+w2.size
        return len(hdr)+8+math.ceil(n/2)+(b1.size+b2.size)*2, None
    raise ValueError(mode)
# per-tensor scale from max abs, biases are kept fp16 elsewhere so they dont eat the error budget
def quant_int8(w):
    s=float(np.max(np.abs(w)))/127.0 if np.max(np.abs(w))>0 else 1.0
    q=np.clip(np.round(w/s),-127,127).astype(np.int8)
    return q.astype(np.float32)*s, s
def quant_int4(w):
    s=float(np.max(np.abs(w)))/7.0 if np.max(np.abs(w))>0 else 1.0
    q=np.clip(np.round(w/s),-7,7).astype(np.float32)
    return q*s, s
def quant_ternary(w):
    s=float(np.mean(np.abs(w))) if np.mean(np.abs(w))>0 else 1.0
    q=np.sign(w)*(np.abs(w)>=0.5*s)
    return q.astype(np.float32)*s, s
