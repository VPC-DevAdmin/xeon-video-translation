"""Frame-exact partitions; preserve parallelism and never blend two mouths."""
import math

POLICY = "speech-shot-window-plan-v1"


def plan(start, end, window, overlap, activity, cuts=()):
    fps=25
    if not all(math.isfinite(x) for x in (start,end,window,overlap)) or not 0<=start<end or window<=0 or overlap<0:
        raise ValueError("Invalid render plan")
    first,last=round(start*fps),round(end*fps);step=round(window*fps);pad=round(overlap*fps)
    if step<1 or step+2*pad+20>450:raise ValueError("Plan exceeds the renderer request limit")
    sections=[first]+sorted({int(c) for c in cuts if first<int(c)<last})+[last]
    intervals=activity.get('intervals',[])
    safe=[round((start+(a['end']+b['start'])/2)*fps) for a,b in zip(intervals,intervals[1:])
          if b['start']-a['end']>=.12]
    windows=[]
    for left,right in zip(sections,sections[1:]):
        cursor=left
        while cursor<right:
            target=min(right,cursor+step)
            if target<right:
                nearby=[i for i in safe if cursor+25<=i<right and abs(i-target)<=20
                        and min(right,i+pad)-max(left,cursor-pad)<=450]
                if nearby: target=min(nearby,key=lambda i:(abs(i-target),i))
                if right-target<72 and right-max(left,cursor-pad)<=450:target=right
            windows.append((cursor/fps,target/fps,max(left,cursor-pad)/fps,min(right,target+pad)/fps))
            cursor=target
    if not windows or round(windows[0][0]*fps)!=first or round(windows[-1][1]*fps)!=last:
        raise ValueError("Incomplete render plan")
    return windows
