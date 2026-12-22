import sys; sys.path.insert(0,'.')
import cv2,glob,json,numpy as np
from vision import webcam_find as wf
def clicks(t): return np.array(json.load(open('data/lab_1210/session_layout_%s.json'%t))['webcam']['points_px'])
L=clicks('172725'); M=clicks('155915'); C=clicks('154014')
def lin(a,b,v0,v1): return np.stack([np.linspace(a,b,17),np.linspace(v0,v1,17)],1)
T={'webcam_setup':lin(514,1740,875,862),'row_check':C,'webcam_place_raw_155':lin(511,1699,745,731),'webcam_place_raw_160':M,'row_after':M}
n=dict(right=0,wrong=0,ref=0)
for f in sorted(glob.glob('data/lab_1210/webcam/*')):
    if '_positions' in f or f.endswith('webcam_setup_153519.jpg'): continue
    b=f.split('/')[-1]; t=next((v for k,v in T.items() if b.startswith(k)),L)
    try: pts,rep=wf.find_faces(cv2.imread(f))
    except wf.FindError as e: n['ref']+=1; print('REFUSED',b,str(e)[:260]); continue
    d=np.asarray(pts)-t; m=abs(d[:,0]).max(); k='right' if m<25 else 'wrong'; n[k]+=1
    print(k,b,'max du %.1f mean %.1f max dv %.1f'%(m,d[:,0].mean(),abs(d[:,1]).max()),rep['found_by'],rep['seams_found'],rep['resid_px'],rep['outside_grey_rel'],rep['face_grey_min_rel'])
print(n)
for f in sorted(glob.glob('data/lab_1207/webcam/*'))+sorted(glob.glob('data/lab_1203/webcam/row*')):
    if 'positions' in f: continue
    im=cv2.imread(f)
    if im is None: continue
    try: pts,rep=wf.find_faces(im); print(f,'FOUND',rep['found_by'],pts[0],pts[16],rep['seams_found'])
    except wf.FindError as e: print(f,'refused')
