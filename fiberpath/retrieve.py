"""Fetch public originals from the challenge host. No upload and no third-party credentials."""
from .data import ROOT,DATA,DIGEST
from pathlib import Path
import sys,hashlib,shutil,json,re,time,subprocess
ORIGIN='https://dl.ash2txt.org/datasets/fiber-skeletons/'
V4='Dataset004_sk-fibers-binary-20250728/'
DESC=Path(__file__).with_name('extra_sources.json')
CHECK=Path(__file__).with_name('extra_sha256.json')

def checksum(f):
    with f.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def fetchfile(rel,known=None):
    if not re.fullmatch(r'[a-zA-Z0-9_./-]+',rel) or '..' in rel or rel.startswith('/'):raise ValueError(rel)
    path=ROOT/'raw'/rel
    if not path.is_file():
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix(path.suffix+'.part')
        args=['curl','-fSLs','--connect-timeout','9','--max-time','260','--limit-rate','8M','--proto','=https','--proto-redir','=https','-o',str(tmp),ORIGIN+rel]
        if tmp.exists():args[1:1]=['-C','-']
        p=subprocess.run(args)
        if p.returncode:raise IOError(f'curl returned {p.returncode} for {rel}')
        if tmp.stat().st_size<1024:raise IOError('Response too small: '+rel)
        if known and checksum(tmp)!=known:raise IOError('Checksum mismatch: '+rel)
        tmp.rename(path)
        time.sleep(.6)
    h=checksum(path)
    if known and known!=h:raise IOError('Checksum mismatch: '+rel)
    print(rel.split('/')[-1],path.stat().st_size,h[:10],flush=True)
    return h
def fetch(groups):
    files=json.loads(DESC.read_text('utf8'))
    expected=json.loads(CHECK.read_text('utf8')) if CHECK.is_file()else {}
    result={}
    if 'archive' in groups:fetchfile('fiber-skeletons.zip',DIGEST)
    for k,names in files.items():
        if k[:2]not in groups:continue
        for rel in names:
            if expected and rel not in expected:raise ValueError('No checksum for '+rel)
            result[rel]=fetchfile(V4+rel,expected.get(rel))
            if not expected:
                (ROOT/'raw'/'extra_local.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result
if __name__=='__main__':fetch(sys.argv[1:]or ['archive','s1','s3','s5'])

