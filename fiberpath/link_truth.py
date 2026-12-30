"""Link audit against hidden WebKnossos centerlines. Never used during prediction.
The two sides are scored separately. Unmatched flanks remain unknown.
"""
from collections import Counter,defaultdict
import numpy as np
from scipy.spatial import cKDTree
from .data import tracks,select,CACHE,cumulative,resample
from .geometry import evaluate_path

class AnchorIndex:
    def __init__(self,tile):
        self.traces={k:p for k,p in tracks(tile) if len(p)>=7}
        seq=list(self.traces.values())
        self.idx=np.repeat(np.array(list(self.traces),np.int64),list(map(len,seq)))
        self.pos=np.concatenate([np.arange(len(v)) for v in seq])
        self.tree=cKDTree(np.concatenate(seq,axis=0))
    def assign(self,arm,radius=4.,extent=12.,vote=.75):
        """Use a tip-first arm. Calls require support at 7 or more unit sample locations."""
        if len(arm)<2:return None
        s=min(extent,int(cumulative(arm)[-1]))
        if s<6:return None
        d,j=self.tree.query(resample(arm,np.arange(s+1)))
        ids=self.idx[j];counts=Counter(ids[d<=radius])
        if not counts:return None
        k,hits=counts.most_common(1)[0]
        if hits<vote*len(ids):return None
        keep=(ids==k)&(d<=radius);u=np.flatnonzero(keep)
        positions=self.pos[j[keep]]
        raw=positions[-1]-positions[0]
        if abs(raw)<.5*(u[-1]-u[0]):return None
        direction=int(np.sign(raw))
        tip=float(np.median(positions-direction*u))
        return int(k),tip,direction,float(d[keep].mean()),int(hits)
    def pair(self,arm0,arm1,bridge=None,radius=4.,extent=12.,vote=.75):
        a=self.assign(arm0,radius,extent,vote);b=self.assign(arm1,radius,extent,vote)
        start=arm0[0];end=arm1[0]
        euclid=float(np.linalg.norm(end-start))
        out=dict(left_id=a[0]if a else None,right_id=b[0]if b else None,
                 length=round(euclid,4),kind='unknown',ordered=0,hd95=None,supported=0,
                 span=None,gap_q95=None,endpoint_jump=None)
        if a is None or b is None:return out
        if a[0]!=b[0]:
            out['kind']='different';return out
        out['kind']='same'
        v=self.traces[a[0]]
        step=(b[1]-a[1])*b[2]
        out['span']=step
        out['ordered']=int(b[2]==-a[2]and step>0)
        if bridge is not None and step>0:
            i,j=[int(np.clip(round(d[1]),0,len(v)-1))for d in (a,b)]
            truth=v[min(i,j):max(i,j)+1]
            if len(truth)<2:return out
            if j<i:truth=truth[::-1]
            p=resample(bridge,np.linspace(0.,cumulative(bridge)[-1],max(2,int(np.ceil(cumulative(bridge)[-1]))+1)))
            forward=cKDTree(truth).query(p)[0]
            back=cKDTree(p).query(truth)[0]
            h=float(max(np.percentile(z,95)for z in (forward,back)))
            e=float(max(np.linalg.norm(p[z]-truth[z]) for z in (0,-1)))
            out.update(hd95=round(h,4),gap_q95=round(float(np.percentile(forward,95)),4),
                       endpoint_jump=round(e,4),supported=int(out['ordered'] and h<=4 and e<=8))
        return out
    def score(self,traces,**kw):
        """AFV arrays are in XYZ. Never include another synthetic bridge in an arm."""
        rows=[]
        for i,t in enumerate(traces):
            gaps=sorted(t.get('gaps',[]));p=np.asarray(t['points'])[:,::-1]
            for j,(lo,hi)in enumerate(gaps):
                prev=gaps[j-1][1]if j else 0
                nxt=gaps[j+1][0]if j+1<len(gaps)else len(p)-1
                if not 0<=prev<=lo<hi<=nxt<len(p):raise ValueError((i,j,lo,hi,len(p),gaps))
                result=self.pair(p[prev:lo+1][::-1],p[hi:nxt+1],p[lo:hi+1],**kw)
                rows.append(dict(trace=i,bridge=j,family=int(t['family']),**result))
        return rows

def summary(rows):
    a=Counter(x['kind'] for x in rows)
    n=a['same']+a['different'];good=sum(r['supported']for r in rows)
    return dict(n=len(rows),same=a['same'],wrong=a['different'],unknown=a['unknown'],
                wrong_rate=round(a['different']/n,5)if n else None,
                path_ok=good,known=n,unsupported=a['same']-good)
def run(group):
    from .reference_links import ZONES,unpack
    assert group in ['dev','tune','newdev','newtune']
    for t in select(group):
        index=AnchorIndex(t)
        for method in ['base','pr3170']:
            for when in ['pre','post']:
                f=ZONES/t.key/(method+'_'+when+'.npz')
                if not f.exists():continue
                a=index.score(unpack(f));print(t.key,method,when,summary(a),flush=True)
if __name__=='__main__':
    import sys
    run(sys.argv[1])

