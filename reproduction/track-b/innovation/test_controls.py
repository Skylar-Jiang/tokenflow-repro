"""Check the exact wall clock and FCFS aging inside the patched code."""
import math
import os
from types import SimpleNamespace
import time

os.environ["SGLANG_TB_AGING_PER_S"]="4"
os.environ["SGLANG_TB_AGING_CAP"]="16"
from sglang.srt import track_b_controls as controls
from sglang.srt.managers.schedule_policy import SchedulePolicy


def check():
    clock=controls.BufferClock()
    buffers={"r":4.}
    stalls={"r":0.}
    clock.advance("r",9,20,buffers,stalls)
    assert (buffers["r"],stalls["r"])==(4,0)
    clock.start("r",10)
    clock.advance("r",10.4,20,buffers,stalls)
    assert buffers["r"]==0 and math.isclose(stalls["r"],.2)
    clock.advance("r",10.4,20,buffers,stalls)
    assert math.isclose(stalls["r"],.2)
    buffers["r"]+=6
    clock.advance("r",10.5,20,buffers,stalls)
    assert math.isclose(buffers["r"],4)
    assert controls.bonus(10,30)==16 and controls.bonus(10,8)==0
    now=time.monotonic()
    for sign in (-1,1):
        old=SimpleNamespace(priority=-sign,time_stats=SimpleNamespace(wait_queue_entry_time=now-2))
        new=SimpleNamespace(priority=-6*sign,time_stats=SimpleNamespace(wait_queue_entry_time=now))
        rows=[new,old]
        SchedulePolicy._sort_by_priority_and_fcfs(rows,sign)
        assert rows==[old,new]
    print("Buffer first-token, idempotent elapsed accounting, bounded aging and both FCFS priority signs passed")


if __name__=="__main__":
    check()
