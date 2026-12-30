"""Pinned AFV comparison, separate from the raw-CT tracker and its training.
The research runner loads the upstream MIT detector/spline/gap code from a
hash-checked local snapshot. Three vc_reader operations use the SciPy adapter.
"""
from .data import ROOT,CACHE,volume,select
from .retrieve import checksum
from pathlib import Path
from contextlib import contextmanager
import hashlib,json,sys,time,subprocess,tempfile,os,io
import numpy as np
import torch

META=json.loads(Path(__file__).with_name('reference_manifest.json').read_text(encoding='utf8'))
ORIGIN="https://raw.githubusercontent.com/ScrollPrize/villa/"+META['commit']+"/"
AFV=ROOT/'raw'/'reference'/'afv.pth'
PR=ROOT/'raw'/'reference'/'pr3170.pt'
AFVHASH='6837f3fe8fca123e6ed0b91bb052ce5218ca6eb6889800e4d578b6c8aaf59767'
AFVURL='https://huggingface.co/Qualzz20/afv_fiber_9um/resolve/'+META['model']+'/checkpoint_final.pth'
CODE=CACHE/'reference'/'afv_ref'
ADAPTED=CACHE/'reference'/'afv_cpu_ops'
ZONES=CACHE/'zones'
REWRITE={
'from vc_reader.resident import sample_array':'from fiberpath.reference_nd import sample_array',
'from vc_reader.geometry import label_components':'from fiberpath.reference_nd import label_components',
'import vc_reader.transforms as A':'from fiberpath import reference_nd as A',
'from vc_reader.geometry import fill_holes':'from fiberpath.reference_nd import fill_holes',
'from vesuvius.models.run.tta import infer_with_tta':'from fiberpath.reference_nd import infer_with_tta'}
def download(p,url,digest):
    if not p.exists():
        p.parent.mkdir(exist_ok=True,parents=True)
        tmp=p.with_suffix(p.suffix+'.part')
        subprocess.run(['curl','--proto','=https','--proto-redir','=https','-fsSL','--connect-timeout','12','--max-time','540',url,'-o',str(tmp)],check=True)
        if checksum(tmp)!=digest:raise ValueError('Invalid SHA-256 for '+p.name)
        tmp.rename(p)
    if checksum(p)!=digest:raise ValueError('Invalid SHA-256 for '+p.name)
def acquire():
    download(AFV,AFVURL,AFVHASH)
    download(PR,META['pr3170']['url'],META['pr3170']['sha256'])
    for rel,h in META['sha256'].items():
        download(CODE/rel,ORIGIN+META['path']+rel,h)
    license_file=CODE/'LICENSE'
    if not license_file.exists():
        subprocess.run(['curl','--proto','=https','--proto-redir','=https','-fsSL',ORIGIN+'LICENSE','-o',str(license_file)],check=True)

def load_reference():
    """Keep the audited source intact, adapt imports in an isolated sibling directory."""
    for rel,h in META['sha256'].items():
        original=CODE/rel
        if checksum(original)!=h:raise ValueError('Upstream sources changed: '+rel)
        target=ADAPTED/rel
        if not rel.endswith('.py'):continue
        b=original.read_text(encoding='utf8')
        for a,c in REWRITE.items():b=b.replace(a,c)
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists() or target.read_text(encoding='utf8')!=b:
            target.write_text(b,encoding='utf8')
        if rel.endswith('expander.py'):
            token="2<=p['distanceVoxels']<=45 and support>=39.5"
            if b.count(token)!=1:raise ValueError('Unexpected reference support condition')
            target.with_name('expander3170.py').write_text(b.replace(token,token.replace('39.5','8.0')),encoding='utf8')
        if rel.endswith('stitch.py'):
            if b.count('MIN_SCORE = .9')!=1:raise ValueError('Unexpected reference score')
            variant=b.replace('from .expander import Expander','from .expander3170 import Expander').replace('MIN_SCORE = .9','MIN_SCORE = .99')
            target.with_name('stitch3170.py').write_text(variant,encoding='utf8')
    lic=(CODE/'LICENSE').read_bytes()
    if b'MIT License' not in lic:raise ValueError('Expected upstream MIT notice')
    (ADAPTED/'LICENSE').write_bytes(lic)
    if str(ADAPTED.parent) not in sys.path:sys.path.insert(0,str(ADAPTED.parent))

def detector(device):
    from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
    if checksum(AFV)!=AFVHASH:raise ValueError('Wrong AFV model')
    x=torch.load(AFV,map_location='cpu',weights_only=True,mmap=True)
    cfg=x['init_args'];plans=cfg['plans']['configurations'][cfg['configuration']]
    assert list(plans['patch_size'])==[128,128,128]
    params=plans['architecture']['arch_kwargs'].copy()
    assert plans['architecture']['network_class_name'].endswith('.ResidualEncoderUNet')
    assert params['conv_op'].endswith('Conv3d') and params['norm_op'].endswith('InstanceNorm3d')
    assert params['nonlin'].endswith('LeakyReLU') and params['dropout_op'] is None
    params.update(conv_op=torch.nn.Conv3d,norm_op=torch.nn.InstanceNorm3d,nonlin=torch.nn.LeakyReLU)
    model=ResidualEncoderUNet(input_channels=1,num_classes=4,deep_supervision=False,**params)
    model.load_state_dict(x['network_weights'],strict=True)
    model=model.eval().to(device)
    if str(device).startswith('cuda'):
        model=torch.nn.utils.convert_conv3d_weight_memory_format(model,torch.channels_last_3d)
    return model

def detect_one(model,ct,device,pause=.015):
    from afv_cpu_ops.predict import predict_fibers
    started=time.monotonic()
    def note(i,n):
        if i in [1,3,n]or i%50==0:
            mb=torch.cuda.max_memory_allocated()//2**20 if str(device).startswith('cuda')else 0
            print('AFV',i,n,round(time.monotonic()-started,1),mb,flush=True)
        if i%4==0 and pause:
            if str(device).startswith('cuda'):torch.cuda.synchronize()
            time.sleep(pause*4)
    return predict_fibers(model,ct,(128,128,128),device=torch.device(device),mirror=False,progress=note)

def write_lines(path,lines):
    lengths=np.asarray([len(t[1])for t in lines],dtype=np.int64)
    points=np.concatenate([t[1]for t in lines],axis=0) if lines else np.empty((0,3))
    np.savez_compressed(path,lengths=lengths,points=points,vertical=np.array([t[0]=='V'for t in lines],bool))
def read_lines(path):
    with np.load(path,allow_pickle=False)as d:
        pts=d['points'];ends=np.cumsum(d['lengths'])
        if not len(ends):return []
        assert ends[-1]==len(pts)
        return [('V'if v else'H',p)for v,p in zip(d['vertical'],np.split(pts,ends[:-1]),strict=True)]
def extract(a):
    from afv_cpu_ops.splines import extract_splines,threshold_to_u8
    return extract_splines(a,threshold_to_u8(60.))
def run_det(group,device,index=None,mode='both'):
    load_reference()
    assert group in ('dev','tune','newdev','newtune','scroll3','blind','more5')
    if mode not in ('both','predict','splines'):raise ValueError(mode)
    torch.set_num_threads(3)
    if str(device).startswith('cuda'):torch.cuda.set_per_process_memory_fraction(.415)
    model=None
    tiles=select(group)
    if index is not None:tiles=[tiles[index]]
    for t in tiles:
        p=ZONES/t.key;p.mkdir(exist_ok=True,parents=True)
        pf=p/'probs.npy';sf=p/'splines.npz'
        if sf.exists()and mode!='predict':
            print(t.key,'cached',len(read_lines(sf)),flush=True);continue
        if not pf.exists()and mode!='splines':
            if model is None:model=detector(device)
            print(t.key,device,flush=True)
            a=detect_one(model,volume(t),device)
            tmp=p/'probs.tmp.npy'
            np.save(tmp,a,allow_pickle=False);tmp.replace(pf);del a
        if mode!='predict':
            start=time.perf_counter()
            lines=extract(np.load(pf,mmap_mode='r',allow_pickle=False))
            tmp=p/'pieces.tmp.npz'
            write_lines(tmp,lines);tmp.replace(sf)
            print(t.key,len(lines),'pieces',round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('group');ap.add_argument('--index',type=int)
    ap.add_argument('--mode',choices=['both','predict','splines'],default='both')
    ap.add_argument('--device',default='cuda'if torch.cuda.is_available()else'cpu')
    opt=ap.parse_args()
    if opt.group=='setup':acquire()
    else:run_det(opt.group,opt.device,opt.index,opt.mode)

