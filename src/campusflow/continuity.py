"""Reconnect short track gaps using appearance and movement.

Joined identities are hypotheses, and interpolated boxes are explicitly marked
observed=False. Original observations are never changed or removed.
"""
from __future__ import annotations
import bisect
import cv2
import numpy as np
import pandas as pd


def inside_solid(context, x: float, y: float) -> bool:
    """Whether a point lies in a building/solid polygon of the scene context."""
    return bool(context and any(cv2.pointPolygonTest(p,(float(x),float(y)),False)>=0 for p in context.get('solids',[])))


def in_occlusion(context, x: float, y: float) -> bool:
    """Whether a point lies in a user-marked occlusion polygon."""
    return bool(context and any(cv2.pointPolygonTest(p,(float(x),float(y)),False)>=0 for p in context.get('occlusions',[])))


def velocity(group: pd.DataFrame, tail: bool, window: float = .8) -> np.ndarray:
    t=group.timestamp_seconds.to_numpy(dtype=float)
    mask=t>=t[-1]-window if tail else t<=t[0]+window
    sample=group.loc[mask]
    times=sample.timestamp_seconds.to_numpy(dtype=float)
    if len(times)<3 or times[-1]-times[0]<.2:
        return np.zeros(2)
    times=times-times.mean();den=float(times@times)
    coords=sample[['center_x','center_y']].to_numpy(dtype=float)
    return times @ (coords-coords.mean(axis=0)) / den


def proposals(tracks: pd.DataFrame, gap_limit: float = 1.5, context=None) -> tuple[dict, list[dict]]:
    """Generate plausible same-class endpoint pairs before image comparison."""
    ends={}
    for track_id,g in tracks[tracks.class_name.isin(['pedestrian', 'vehicle'])].groupby('track_id',sort=False):
        g=g.sort_values('timestamp_seconds')
        if len(g)<4 or g.timestamp_seconds.iloc[-1]-g.timestamp_seconds.iloc[0]<.2:continue
        a,b=g.iloc[0],g.iloc[-1]
        ends[int(track_id)]={'first':a,'last':b,'v_first':velocity(g,False),'v_last':velocity(g,True)}
    ordered=sorted(ends,key=lambda i:float(ends[i]['first'].timestamp_seconds))
    starts=[float(ends[i]['first'].timestamp_seconds) for i in ordered]
    candidates=[]
    for left,source in ends.items():
        a=source['last']; t=float(a.timestamp_seconds)
        low=bisect.bisect_right(starts,t+.03);high=bisect.bisect_right(starts,t+gap_limit)
        va=source['v_last'];speed_a=float(np.linalg.norm(va))
        for right in ordered[low:high]:
            if left==right:continue
            target=ends[right];b=target['first'];dt=float(b.timestamp_seconds)-t
            if a.class_name != b.class_name:continue
            if a.class_name == 'pedestrian' and any(inside_solid(context,float(a.center_x)+(float(b.center_x)-float(a.center_x))*q,
                                float(a.center_y)+(float(b.center_y)-float(a.center_y))*q)
                   for q in (.25,.5,.75)):
                continue
            # Only an endpoint in a marked occlusion may bridge more than 1.5 s.
            if dt>1.5 and not (in_occlusion(context,float(a.center_x),float(a.center_y)) or in_occlusion(context,float(b.center_x),float(b.center_y))):continue
            vb=target['v_first'];speed_b=float(np.linalg.norm(vb))
            if speed_a<3 or speed_b<3:continue
            delta=np.array([float(b.center_x-a.center_x),float(b.center_y-a.center_y)])
            error=float(np.linalg.norm(delta-(va+vb)*.5*dt))
            if error > 10+7*dt:continue
            if float(va@vb)/(speed_a*speed_b)<.4:continue
            wa=float(a.x2-a.x1);wb=float(b.x2-b.x1);ha=float(a.y2-a.y1);hb=float(b.y2-b.y1)
            if min(wa,wb,ha,hb)<=0 or not .6<=wa/wb<=1.67 or not .6<=ha/hb<=1.67:continue
            candidates.append({'left':left,'right':right,'gap':dt,'motion_error':error,'motion_cost':error/(10+7*dt)})
    return ends,candidates


def descriptor(frame: np.ndarray, row: pd.Series) -> np.ndarray | None:
    h,w=frame.shape[:2]; x1,y1,x2,y2=[float(row[k]) for k in ('x1','y1','x2','y2')]
    # Central crop limits background influence; HS is less sensitive to shadows
    # than raw brightness, but remains imperfect for tiny or occluded people.
    dx=(x2-x1)*.15;dy=(y2-y1)*.15
    x1=max(0,int(x1+dx));x2=min(w,int(x2-dx));y1=max(0,int(y1+dy));y2=min(h,int(y2-dy))
    if x2-x1<4 or y2-y1<4:return None
    hsv=cv2.cvtColor(frame[y1:y2,x1:x2],cv2.COLOR_BGR2HSV)
    hist=cv2.calcHist([hsv],[0,1],None,[12,8],[0,180,0,256]).ravel().astype(float)
    total=hist.sum()
    return hist/total if total else None


def choose_links(candidates: list[dict], descriptors: dict, ambiguity: float = .12) -> list[dict]:
    scored=[]
    for c in candidates:
        a=descriptors.get((c['left'],'last'));b=descriptors.get((c['right'],'first'))
        if a is None or b is None:continue
        # Bhattacharyya coefficient: 1 indicates matching normalized histograms.
        similarity=float(np.sqrt(a*b).sum())
        if similarity<.72:continue
        scored.append({**c,'appearance_similarity':similarity,'cost':.55*c['motion_cost']+.45*(1-similarity)})
    outgoing={};incoming={}
    for c in scored:outgoing.setdefault(c['left'],[]).append(c);incoming.setdefault(c['right'],[]).append(c)
    chosen=[]
    for c in sorted(scored,key=lambda item:item['cost']):
        out=sorted(outgoing[c['left']],key=lambda x:x['cost']);inc=sorted(incoming[c['right']],key=lambda x:x['cost'])
        if out[0] is not c or inc[0] is not c:continue
        if len(out)>1 and out[1]['cost']-c['cost']<ambiguity:continue
        if len(inc)>1 and inc[1]['cost']-c['cost']<ambiguity:continue
        chosen.append(c)
    return chosen


def reconnect(tracks: pd.DataFrame, links: list[dict]) -> pd.DataFrame:
    parent={int(i):int(i) for i in tracks.track_id.unique()}
    def root(x):
        while parent[x]!=x:x=parent[x]
        return x
    for link in sorted(links,key=lambda x:x['left']):
        left,right=link['left'],link['right'];parent[root(right)]=root(left)
    result=tracks.copy();result['original_track_id']=result.track_id
    result['track_id']=result.track_id.map(lambda x:root(int(x)))
    return result.sort_values(['track_id','timestamp_seconds']).reset_index(drop=True)


def fill_gaps(tracks: pd.DataFrame, fps: float, offset: float, max_gap: float = 1.0, context=None) -> pd.DataFrame:
    """Interpolate only bracketed pedestrian gaps, preserving all original observations."""
    additions=[]
    numeric=('x1','y1','x2','y2','center_x','center_y','bottom_center_x','bottom_center_y','confidence')
    for _,group in tracks[tracks.class_name.eq('pedestrian')].groupby('track_id',sort=False):
        # Avoid making stationary background false detections more persistent.
        # This can also leave a truly stationary person unfilled.
        extent=max(float(group.center_x.max()-group.center_x.min()),float(group.center_y.max()-group.center_y.min()))
        if extent < 6:continue
        rows=group.sort_values('timestamp_seconds').to_dict('records')
        for a,b in zip(rows,rows[1:]):
            t1,t2=float(a['timestamp_seconds']),float(b['timestamp_seconds']);dt=t2-t1
            if dt<=1.5/fps or dt>max_gap:continue
            start=round((t1-offset)*fps);end=round((t2-offset)*fps)
            for index in range(start+1,end):
                t=offset+index/fps
                if not t1<t<t2:continue
                alpha=(t-t1)/dt;item=a.copy()
                for k in numeric:
                    if k in a and k in b:item[k]=float(a[k])*(1-alpha)+float(b[k])*alpha
                if inside_solid(context,item['center_x'],item['center_y']):continue
                item['timestamp_seconds']=t;item['observed']=False;item['detection_id']=-1;item['frame_index']=-1;item['filename']='';item['section']=-1
                additions.append(item)
    return pd.concat([tracks,pd.DataFrame(additions)],ignore_index=True).sort_values(['track_id','timestamp_seconds']).reset_index(drop=True) if additions else tracks.copy()
