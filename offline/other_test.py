from common.config import Config
from vision.tm_discard import *
from vision.edge_review import retry_edge
from pathlib import Path
import sys
folder=Path(sys.argv[1])
d=DiscardDetector(Config.load())
def read(s):return cv.imread(str(next((folder/'input').glob('*_'+s+'.png'))))
b=read('base');d.set_first_baseline(b)
for i in range(1,11):
 k='%02d'%i
 exp=json.load(open(folder/k/'result.json'))['result']
 for j in ('a','b'):
  f=read(k+j);old=d.check(b,f);n=retry_edge(d,b,f,old)
  print(k+j,exp,old['status'],old.get('seat_check'),n['status'],n is old)
 b=f
