"""AFV from one CT block. Upstream pre- and post-cleanup results are kept separately."""
import sys,tempfile,pathlib,collections
from .reference import *
from .data import select,volume
from .geometry import path_length
def pack(file,traces):
    a=[(int(r['family']),np.asarray(r['points']),np.array(r.get('gaps',[]),dtype=np.int32).reshape(-1,2)) for r in traces]
    def cat(col,dim):
        return np.concatenate([item[col]for item in a]) if a else np.empty((0,dim))
    tmp=file.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,xyz=cat(1,3),gaps=cat(2,2),family=[r[0]for r in a],
                        n=[len(r[1])for r in a],ng=[len(r[2]) for r in a])
    tmp.replace(file)
def unpack(file):
    with np.load(file,allow_pickle=False) as d:
        if not len(d['family']):return []
        assert d['n'].sum()==len(d['xyz']) and d['ng'].sum()==len(d['gaps'])
        return [dict(points=pts,family=int(f),gaps=g.tolist())for pts,f,g in
                zip(np.split(d['xyz'],d['n'].cumsum()[:-1]),d['family'],
                    np.split(d['gaps'],d['ng'].cumsum()[:-1]),strict=True)]
def prep(vol):
    from afv_cpu_ops.cleanup import ExteriorBlack
    shape=np.array(vol.shape[::-1]);base=np.zeros(3,int)
    black=ExteriorBlack(base,shape);black.add(vol,base)
    return black
def cleanup(traces,black):
    from afv_cpu_ops.cleanup import clean
    return clean(traces,45.,100.,black,16.)
def expand(s,ct,detector,um=None):
    from afv_cpu_ops.extend.gap_model import geometry_features
    from afv_cpu_ops.extend.ct_support import CTSupport
    vox=um or float(detector.metadata["voxelMicrons"])
    support=CTSupport(lambda lo,hi:ct[tuple(slice(a,b)for a,b in zip(lo[::-1],hi[::-1]))],ct.shape[::-1])
    def score(proposals,row):
        feat=np.stack([geometry_features(x['a'],x['b'],x['context'],family=row['family'],voxel_microns=vox)for x in proposals])
        return detector.score(feat)
    counter=collections.Counter()
    def measure(a,b):
        v=support.features(a,b);counter[v['status']]+=1
        if v['status']=='unavailable':raise ValueError(v.get('error','ROI sampling failed'))
        return dict(state="available" if v["valid"] else "unavailable",status=v["status"])
    out=s.expand(score,measure)
    return out,counter
def detail(a):
    lengths=np.array([path_length(x['points'])[-1]for x in a])
    return dict(fibers=len(a),gaps=sum(len(x.get('gaps',[]))for x in a),voxels=int(round(lengths.sum())),
                len200=int((lengths>=200).sum()),len350=int((lengths>=350).sum()))
def run_tile(t,mode='all'):
    load_reference()
    from afv_cpu_ops.extend.stitch import Stitcher
    from afv_cpu_ops.extend.stitch3170 import Stitcher as Alternative
    from afv_cpu_ops.extend.gap_model import Predictor
    if checksum(PR)!=META['pr3170']['sha256']:raise ValueError('Invalid 3170 weights')
    raw=read_lines(ZONES/t.key/'splines.npz')
    ct=volume(t)
    black=prep(ct)
    shape=np.array(ct.shape[::-1]);base=np.zeros(3,int)
    root=ZONES/t.key
    torch.set_num_threads(1)
    for name,cls,weights in [('base',Stitcher,CODE/'extend'/'gap_model.pt'),('pr3170',Alternative,PR)]:
        if mode not in ('all',name):continue
        if (root/(name+'_post.npz')).exists():continue
        start=time.perf_counter()
        with tempfile.TemporaryDirectory(dir=str(root),prefix='compare_') as work:
            s=cls(work)
            try:
                s.add_block('block-0',base.tolist(),shape.tolist(),raw,(base,shape))
                if name=='base':
                    b=s.stitched()
                    pack(root/'chains.npz',b)
                    pack(root/'chains_post.npz',cleanup(b,black))
                m=Predictor(weights)
                r,stats=expand(s,ct,m)
                pack(root/(name+'_pre.npz'),r)
                c=cleanup(r,black);pack(root/(name+'_post.npz'),c)
                print(t.key,name,'voxel',m.metadata['voxelMicrons'],'pieces',len(raw),detail(r),detail(c),
                      dict(stats),round(time.perf_counter()-start,2),flush=True)
            finally:s.close()
if __name__=='__main__':
    ts=select(sys.argv[1])
    if len(sys.argv)>2:ts=[ts[int(sys.argv[2])]]
    for t in ts:run_tile(t)

