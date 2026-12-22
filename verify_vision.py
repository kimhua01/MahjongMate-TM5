"""Replay with no ROS, no motion and no network."""
import os,tempfile,subprocess,sys
from pathlib import Path
import cv2 as cv
import numpy as np
from common.config import Config
from vision.tm_discard import DiscardDetector
from app.auto_center import AutoCenter
from vision.edge_review import retry_edge

def verify(ok,message):
    if not ok: raise RuntimeError(message)
    print('PASS',message,flush=True)

def run():
    os.chdir(Path(__file__).resolve().parent)
    cfg=Config.load()
    def read(key):
        return cv.imread(str(next(Path('offline/frames').glob('*_'+key+'.jpg'))))
    d=DiscardDetector(cfg)
    d.set_first_baseline(read('001_base'))
    base=read('002_after')
    def loop(b):
        x=AutoCenter(cfg,None,None,lambda e:None,tmp,detector=d,say=lambda s:None)
        x.base=b.copy()
        return x
    with tempfile.TemporaryDirectory() as tmp:
        saved={}
        for tag,seat in [('004','N A'),('008','4s L'),('013','C R'),('018','3p R')]:
            if tag in ('013','018'):
                t=saved['008' if tag=='013' else '013']
                base[t['area']]=t['under']
            obj=loop(base)
            a,b=read(tag+'_a'),read(tag+'_b')
            verify(obj._look(a) is None and obj._look(b)==seat,tag+' two real frames '+seat)
            saved[tag]=obj.placed[-1]
            base=obj.base.copy()
        for tag in ('019','020','021','026','028'):
            if tag=='028':
                t=saved['004']
                base[t['area']]=t['under']
            f=read(tag+'_check')
            old=d.check(base,f)
            new=retry_edge(d,base,f,old)
            if tag!='021':
                verify(not new['accepted'],tag+' rejected: '+new['reason'])
                continue
            verify(old['reason']=='multiple changes' and new['accepted']
                   and new['tile']=='4m' and new['seat']=='across','021 edge: '+new['reason'])
            obj=loop(base)
            verify(obj._look(f) is None and np.array_equal(obj.base,base),'single image never queued')
            verify(obj._look(f.copy())=='4m A','duplicated image logic only (not two real frames)')
            # Move the nuisance patch inside the table. This must fail closed.
            noisy=f.copy()
            noisy[10:65,1235:1345]=base[10:65,1235:1345]
            noisy[850:905,1200:1310]=f[10:65,1235:1345]
            old=d.check(base,noisy)
            verify(old['reason']=='multiple changes' and not retry_edge(d,base,noisy,old)['accepted'],
                   'second change inside table refused')
            # Same nuisance pattern over four earlier real two-frame discards.
            prior=read('002_after')
            for k,expected in [('004','N A'),('008','4s L'),('013','C R'),('018','3p R')]:
                if k in ('013','018'):
                    q=saved['008' if k=='013' else '013']
                    prior[q['area']]=q['under']
                prior[:90,1200:1400]=base[:90,1200:1400]
                obj=loop(prior)
                calls=[]
                for side in ('a','b'):
                    frame=read(k+'_'+side)
                    frame[:90,1200:1400]=f[:90,1200:1400]
                    calls.append(obj._look(frame))
                verify(calls==[None,expected],k+' synthetic edge '+repr(calls))
                prior=read(k+'_b')
    for name in ('short_1221','script'):
        p=subprocess.run([sys.executable,'tools/demo_script.py','--script','data/demo/script_1221/'+name+'.json'], stdout=subprocess.PIPE)
        verify(p.returncode==0,'simulation '+name)
    print('OFFLINE PASS / No arm commands')
if __name__=='__main__': run()
