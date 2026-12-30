"""Measure geometric and annotation support for each exported gap; known identity and path agreement differ."""
import numpy as np
from .link_truth import AnchorIndex,summary
from .data import select,volume,CACHE,cumulative
from .reference_links import ZONES,unpack,load_reference,prep,cleanup
from .join import Policy,reconcile,assemble
from .probe import get

def gap_stats(index,traces,size,**kw):
    a=index.score(traces,**kw)
    for r in a:
        t=traces[r['trace']];i=r['bridge']
        s,e=t['gaps'][i]
        p=np.asarray(t['points'])
        left,right=p[s],p[e];middle=(left+right)/2
        r['edge']=round(float(np.minimum(p[[s,e]],size-1-p[[s,e]]).min()),4)
        r['midpoint']=[round(float(v),4)for v in middle]
        r['track_length']=round(float(cumulative(p)[-1]),4)
    return a

def report(a):
    for subset,fn in [('all',lambda r:True),('inside',lambda r:r['edge']>=40),('outside',lambda r:r['edge']<40),
                      ('long',lambda r:r['length']>=20),('verylong',lambda r:r['length']>=40)]:
        r=[x for x in a if fn(x)]
        s=summary(r)
        print(subset,*(s[m]for m in ['n','same','wrong','unknown','path_ok']),int(sum(x['span']for x in r if x['supported'])))
def explore(group):
    assert group in ('largetune','largedev')
    load_reference()
    allr={}
    for t in select(group):
        index=AnchorIndex(t)
        tr,tips,pairs,p,d,f=get(t,None,None)
        v=volume(t);black=prep(v)
        def rec(name,b):allr.setdefault(name,[]).extend(gap_stats(index,b,t.size))
        for mode in ['chains','base','pr3170']:
            rec(mode,unpack(ZONES/t.key/(mode+'_post.npz')))
        for mode,c,m in [('geometry',3.2,.9),('geometry',6.,.9),('bilateral',3.2,.9),('bilateral',5.2,.9),('bilateral',6.5,.5)]:
            policy=Policy(mode=mode,ceiling=c,margin=m,blend=0.0 if mode=='geometry'else .6)
            links,x=reconcile(tr,tips,pairs,p,f,v.shape[::-1],policy)
            rec(mode+'_'+str(c),cleanup(assemble(tr,links),black))
    for name,a in allr.items():
        print(name);report(a)
if __name__=='__main__':
    import sys
    explore(sys.argv[1])

