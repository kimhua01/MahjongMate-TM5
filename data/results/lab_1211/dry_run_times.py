import sys,copy,json; sys.path.insert(0,'.')
from tests.test_arrive import cfg, actions
from robot.arm import FakeArm
def run(c):
    out={}
    for name,fn in (("pick 1",lambda a:a.pick_discard(1,0)),("pick 9",lambda a:a.pick_discard(9,0)),("pick 17",lambda a:a.pick_discard(17,0)),("push 2",lambda a:a.push([4,5])),("reveal 11",lambda a:a.reveal(list(range(1,12)))),("nod",lambda a:a.nod())):
        arm=FakeArm(c,echo=False); a=actions(arm,c); a.go_photo(); t=arm.sim_time_s; fn(a); out[name]=round(arm.sim_time_s-t,1)
    return out
print("old S1 fixed",run(cfg(1,robot__wait_mode="fixed",pick__release_z=129.1)))
for s in (1,2,3): print("S%d arrive"%s,run(cfg(s)), "pick at 129.1:", run(cfg(s,pick__release_z=129.1))["pick 9"])
