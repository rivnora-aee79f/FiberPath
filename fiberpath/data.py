"""Only published data. Use local Z,Y,X coordinates at native voxel spacing."""
from collections import defaultdict, Counter
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
import io, re, zipfile, json
import xml.etree.ElementTree as ET
import numpy as np
import tifffile

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'raw'/'fiber-skeletons.zip'
DIGEST='28aaad88aa31c37c9bf5412cd9c451db6035af34103ca7435fb7662bb9cf1fd1'
CACHE=ROOT/'local'
V4ROOT=ROOT/'raw'/'Dataset004_sk-fibers-binary-20250728'
PATTERN=re.compile(r'^fibers_s([15])a?_(\d+)z_(\d+)y_(\d+)x_(\d+)_v\d+\.nml$')
@dataclass(frozen=True)
class Tile:
    key:str
    series:int
    base:tuple
    size:int
    meta:str
    scan:str
    labels:str

def verify_source():
    with DATA.open('rb')as f:
        h=sha256()
        while part:=f.read(8*1024*1024):h.update(part)
    if h.hexdigest()!=DIGEST:raise ValueError('Unexpected dataset digest')
    return True

def tiles():
    out=[]
    with zipfile.ZipFile(DATA)as arc:
        entries=arc.namelist()
        for f in entries:
            m=PATTERN.fullmatch(f.rsplit('/',1)[-1])
            if not m:continue
            k,z,y,x,s=map(int,m.groups());name=f's{k}_{z:05}_{y:05}_{x:05}_{s}'
            [a]=[t for t in entries if t.endswith('/imagesTr/'+name+'_0000.tif')]
            [b]=[t for t in entries if t.endswith('/labelsTr/'+name+'.tif')]
            out.append(Tile(name,k,(z,y,x),s,f,a,b))
    assert len(out)==11
    return sorted(out,key=lambda t:t.key)

def groups():
    t=tiles()
    assert [x.series for x in t]==[1]*5+[5]*6
    return dict(dev=t[:3],tune=t[3:5],blind=t[5:])

def extra_groups():
    desc=json.loads(Path(__file__).with_name('extra_sources.json').read_text(encoding='utf8'))
    extra=defaultdict(list)
    for key,(meta,scan) in sorted(desc.items()):
        n,z,y,x,width=map(int,key[1:].split('_'))
        extra[n].append(Tile(key,n,(z,y,x),width,meta,scan,''))
    assert list(map(len,(extra[1],extra[3],extra[5])))==[3,8,9]
    a,b,c=extra[1]
    assert (a.base[0],b.base[0],c.base[0])==(2494,8994,9997)
    g=groups()
    return dict(newdev=[a,c],newtune=[b],largedev=g['dev']+[a,c],
                largetune=g['tune']+[b],full1=g['dev']+g['tune']+extra[1],
                scroll3=extra[3],more5=extra[5])
def select(group):
    if group in ('dev','tune','blind'):return groups()[group]
    return extra_groups()[group]
def verify_extra(group):
    import hashlib
    ck=Path(__file__).with_name('extra_sha256.json')
    if not ck.is_file():ck=ROOT/'raw'/'extra_local.json'
    expected=json.loads(ck.read_text(encoding='utf8'))
    for t in select(group):
        if t.labels:continue
        for rel in (t.scan,t.meta):
            with (V4ROOT/rel).open('rb')as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=expected[rel]:raise ValueError(rel)
    return True

def volume(tile,mask=False):
    ref=tile.labels if mask else tile.scan
    if not ref:raise ValueError('No voxel mask for the extra volumes')
    p=CACHE/('mask'if mask else 'ct')/(tile.key+'.npy')
    if not p.exists():
        p.parent.mkdir(exist_ok=True,parents=True)
        if not tile.labels:
            v=tifffile.imread(V4ROOT/ref)
        else:
            with zipfile.ZipFile(DATA)as arc,arc.open(ref)as f:
                v=tifffile.imread(io.BytesIO(f.read()))
        assert v.shape==(tile.size,)*3 and v.dtype==np.uint8
        np.save(p,v,allow_pickle=False)
    return np.load(p,mmap_mode='r',allow_pickle=False)

def read_path(coords,edges):
    """Geodesic diameter of a tree, with a deterministic tie break."""
    graph=defaultdict(list)
    if len(edges)!=len(coords)-1 or len(coords)<2:return None,0
    for a,b in edges:
        cost=float(np.linalg.norm(coords[a]-coords[b]))
        graph[a].append((b,cost));graph[b].append((a,cost))
    def far(start):
        dist={start:0.};parent={start:None};queue=[start]
        while queue:
            k=queue.pop()
            for j,d in graph[k]:
                if j in dist:continue
                dist[j]=dist[k]+d;parent[j]=k;queue.append(j)
        return max(dist,key=lambda k:(dist[k],k)),parent
    u,parent=far(min(coords))
    if len(parent)!=len(coords):return None,0
    v,parent=far(u);order=[]
    while v is not None:
        order.append(v);v=parent[v]
    p=np.array([coords[i]for i in order],np.float32)
    p=p[np.r_[True,np.any(np.diff(p,axis=0)!=0,axis=1)]]
    return p,sum(len(v)>2 for v in graph.values())

def clip_trace(p,size):
    """Clip segments to the scan, never joining two separated visits."""
    a=p[:-1].astype(float);d=np.diff(p.astype(float),axis=0)
    parallel=d==0
    bad=np.any(parallel & ((a<0)|(a>size-1)),axis=1)
    v=np.where(parallel,1.,d);u=-a/v;w=(size-1-a)/v
    lo=np.maximum(0.,np.where(parallel,-np.inf,np.minimum(u,w)).max(1))
    hi=np.minimum(1.,np.where(parallel,np.inf,np.maximum(u,w)).min(1))
    choices=[];last=None;chain=[]
    for j in np.flatnonzero((hi>lo)& ~bad):
        start=a[j]+d[j]*lo[j];stop=a[j]+d[j]*hi[j]
        if last is None or j!=last+1 or hi[last]<1 or lo[j]>0:
            chain=[start];choices.append(chain)
        chain.append(stop);last=j
    if not choices:return None
    return np.clip(np.asarray(max(choices,key=lambda v:cumulative(v)[-1]),np.float32),0,size-1)
def annotations(tile):
    if tile.labels:
        with zipfile.ZipFile(DATA)as arc:root=ET.fromstring(arc.read(tile.meta))
    else:root=ET.parse(V4ROOT/tile.meta).getroot()
    items=root.findall('thing');summary=Counter(total=len(items));out={}
    origin=np.array(tile.base,dtype=np.float32)
    for item in items:
        s=int(item.get('id'))
        nodes={int(j.get('id')):np.array([float(j.get(k))for k in 'zyx'],dtype=np.float32)-origin for j in item.findall('nodes/node')}
        edges=[(int(e.get('source')),int(e.get('target')))for e in item.findall('edges/edge')]
        p,f=read_path(nodes,edges)
        if p is None or len(p)<2:summary['not_tree']+=1;continue
        summary['has_branch']+=int(bool(f))
        if not np.isfinite(p).all():raise ValueError('non-finite annotation')
        if np.min(p)<0 or np.max(p)>tile.size-1:summary['needs_crop']+=1
        p=clip_trace(p,tile.size)
        if p is None:
            summary['outside']+=1;continue
        assert s not in out
        out[s]=p
    summary['inside']=len(out)
    return out,dict(summary)
def cumulative(p):
    return np.concatenate(([0.],np.cumsum(np.linalg.norm(np.diff(np.asarray(p,np.float64),axis=0),axis=1))))
def resample(p,where=None):
    s=cumulative(p)
    if where is None:where=np.arange(int(s[-1])+1)
    return np.stack([np.interp(where,s,v)for v in p.T],axis=1).astype(np.float32)
def tracks(tile,normdir=True):
    y,counts=annotations(tile)
    for k,p in sorted(y.items()):
        flip=sha256((tile.key+'/'+str(k)).encode()).digest()[0]&1
        if normdir and flip:p=p[::-1]
        yield k,resample(p)
def cases(tile,lead=64,start=32):
    for k,p in tracks(tile):
        if len(p)>=start+lead+1:yield k,p[:start+1].copy(),p[start:start+lead+1].copy()

def describe(tile):
    lab=volume(tile,True)
    a,summary=annotations(tile)
    if not a:return tile.key,summary
    pts=np.rint(np.concatenate(list(a.values()))).astype(int)
    masks=lab[tuple(pts.T)]>0
    v=volume(tile);values=v[tuple(pts.T)]
    return tile.key,summary,dict(seed64=sum(1 for _ in cases(tile)),seed128=sum(1 for _ in cases(tile,128)),
             path_in_mask=round(float(masks.mean()),4),whole_vol=np.quantile(v[::4,::4,::4],[.05,.5,.95]).round(2).tolist(),
             along_path=np.quantile(values,[.05,.5,.95]).round(2).tolist())
if __name__=='__main__':
    verify_source()
    for tile in groups()['dev']:print(describe(tile),flush=True)
