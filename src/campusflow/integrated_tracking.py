"""Cached-detection tracker with motion-guided semantic reinspection.

The same code accepts any run of registered video sections.  Motion is never a
standalone semantic detection: only detector-verified boxes may start tracks.
Called by ``video_workflow.process_video``: ``prepare_cache`` then ``run``.
"""
from __future__ import annotations
import hashlib, json, math, shutil, subprocess, time
from collections import defaultdict, deque
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from campusflow.detect import _nms
from campusflow.continuity import proposals as link_proposals, descriptor, choose_links, reconnect, fill_gaps
from campusflow.scene_schema import load_scene
from campusflow.spatial_events import LINE_KIND_CLASSES

# One source for tracker settings, so run manifests record what actually ran.
# A new track must pass both its class threshold and the evidence threshold.
TRACKER_SETTINGS={'high_threshold':.30,'low_threshold':.10,'track_buffer_frames':30,'match_threshold':.90,
                  'new_track_threshold':{'pedestrian':.30,'vehicle':.70},
                  'new_track_evidence_threshold':{'pedestrian':.40,'vehicle':.70}}


# Crop rechecks (adapted from OATrack): every fifth frame, up to two motion
# candidates plus predicted boxes of tracks lost for 1-3 frames are re-detected
# by the same checkpoint, at most three crops per frame.
RECHECK_SETTINGS={'image_size':640,'confidence':.30,'iou':.50,'motion_proposal_every_frames':5,
                  'max_motion_candidates':2,'max_crops_per_frame':3,'lost_track_max_gap_frames':3,
                  'confirmations_for_new_track':2}

# Pedestrian gaps up to this long are interpolated (observed=False).
INTERPOLATION_MAX_GAP_SECONDS=1.0


class _Detections:
    """Minimal NumPy detection container accepted by Ultralytics BYTETracker."""

    def __init__(self, boxes):
        self.boxes = boxes
        self.conf = np.asarray([box["confidence"] for box in boxes], dtype=np.float32)
        self.cls = np.asarray([box["class_id"] for box in boxes], dtype=np.float32)
        self.xyxy = np.asarray([[box[key] for key in ("x1", "y1", "x2", "y2")] for box in boxes], dtype=np.float32).reshape(-1, 4)
        self.xywh = self.xyxy.copy()
        if len(self.xywh):
            self.xywh[:, 2] -= self.xywh[:, 0]
            self.xywh[:, 3] -= self.xywh[:, 1]
            self.xywh[:, 0] += self.xywh[:, 2] / 2
            self.xywh[:, 1] += self.xywh[:, 3] / 2

    def __getitem__(self, mask):
        indices = np.flatnonzero(mask)
        return _Detections([self.boxes[int(index)] for index in indices])

    def __len__(self):
        return len(self.boxes)


TRACK_COLUMNS={'track_id':'int64','timestamp_seconds':'float64','class_id':'int64','class_name':'object','confidence':'float64',
               'x1':'float64','y1':'float64','x2':'float64','y2':'float64','center_x':'float64','center_y':'float64',
               'observed':'bool','source':'object','gap':'int64','velocity_x':'float64','velocity_y':'float64',
               'frame_seq':'int64','frame_index':'int64','filename':'object','detection_id':'int64',
               'bottom_center_x':'float64','bottom_center_y':'float64'}


def track_table(rows):
    """Return a track table that keeps its columns when nothing was tracked."""
    return pd.DataFrame(rows) if rows else pd.DataFrame({k:pd.Series(dtype=v) for k,v in TRACK_COLUMNS.items()})


def tile_size_for(width: int, height: int) -> int:
    """Scale 640 px tiles above 1080p so objects keep the size the detector expects."""
    return max(640,round(640*max(width,height)/1920))


def section_spans(start: float, duration: float, fps: float = 10.0, length: float = 60.0) -> list[tuple[float, float]]:
    """Split a run into sections, dropping a remainder too short to hold one sample."""
    spans=[(float(s),min(length,start+duration-float(s))) for s in np.arange(start,start+duration,length)]
    return [span for span in spans if int(round(span[1]*fps))>0]


def sections(run: Path, start: float, duration: float):
    chosen=[]
    for folder in sorted(run.glob('section_[0-9][0-9][0-9]')):
        if not (folder/'COMPLETE').is_file(): continue
        manifest=pd.read_csv(folder/'registration.csv')
        selected=manifest[(manifest.timestamp_seconds>=start-.025)&(manifest.timestamp_seconds<start+duration-.025)].copy()
        if selected.empty: continue
        cached=pd.read_parquet(folder/'detections.parquet')
        grouped={int(k):g for k,g in cached.groupby('frame_index',sort=False)}
        for idx,row in selected.iterrows():
            chosen.append((folder/'registered.mp4',int(idx),float(row.timestamp_seconds),grouped.get(int(idx))))
    if not chosen: raise ValueError('No completed section frames in requested time range')
    return sorted(chosen,key=lambda x:x[2])


def prepare_cache(video:Path,run:Path,model:Path,start:float,duration:float,reference:float,device:str="0"):
    """Prepare reusable registered frames and tiled detections for a new scene."""
    import yaml
    from importlib.metadata import version
    from campusflow.extract_frames import extract_frames
    from campusflow.register_frames import register_frames
    from campusflow.detect import detect_frames
    package=Path(__file__).resolve().parent
    video=video.resolve();model=model.resolve();run=run.resolve()
    if not video.is_file() or not model.is_file():raise FileNotFoundError('Video or campusflow_final.pt checkpoint is missing')
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);count=cap.get(cv2.CAP_PROP_FRAME_COUNT);width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));cap.release()
    if fps<=0 or count<=0 or start<0 or duration<=0 or reference<0 or reference>=count/fps:raise ValueError('Invalid video or time range')
    duration=min(duration,count/fps-start)
    if duration<=0:raise ValueError('Start is after the end of the video')
    tile=tile_size_for(width,height)
    def digest(path):
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        return h.hexdigest()
    manifest={'video_sha256':digest(video),'model_sha256':digest(model),'start':start,'duration':duration,'reference':reference,'fps':10,'tile_size':tile,'image_size':960,'ultralytics':version('ultralytics'),
              'code_sha256':{name:digest(package/name) for name in ('extract_frames.py','register_frames.py','detect.py')}}
    run.mkdir(parents=True,exist_ok=True);manifest_path=run/'cache_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:raise ValueError('Existing cache uses different inputs; choose a new run directory')
    if not manifest_path.exists() and any(run.glob('section_*')):raise ValueError('Existing sections have no compatible manifest')
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    work=run/'_work';(work/'config').mkdir(parents=True,exist_ok=True)
    cfg={'project':{'name':'CampusFlow','scene_id':'generic_scene'},
         'video':{'path':str(video),'expected_width':width,'expected_height':height},
         'processing':{'sample_fps':10,'detector':{'model':str(model),'classes':['pedestrian','cycle','vehicle'],'confidence':.10,'iou':.50,'image_size':960,'device':device,'tile_batch_size':24,'tile_frame_batch_size':8}},
         'scene':{'geometry_status':'optional','coordinate_system':'registered_image_pixels','zones':[],'gates':[]}}
    config=work/'config/scene.yaml';config.write_text(yaml.safe_dump(cfg,sort_keys=False))
    for number,(chunk_start,length) in enumerate(section_spans(start,duration)):
        clip=f'{float(chunk_start):g}s_{length:g}s_10fps';target=run/f'section_{number:03d}'
        if (target/'COMPLETE').is_file():continue
        if target.exists():raise FileExistsError(f'Incomplete destination exists: {target}')
        for folder in ('frames','registered','detections'):
            path=work/'outputs'/folder/'generic_scene'/clip
            if folder=='detections':path=path.with_name(f'{clip}__integrated')
            shutil.rmtree(path,ignore_errors=True)
        print(f'Preparing cached section {number+1}: source {chunk_start:.1f}s',flush=True)
        extracted=extract_frames(config,float(chunk_start),length,10)
        registered=register_frames(config,extracted,reference)
        detections=detect_frames(config,registered,0,run_name='integrated',tile_size=tile)
        partial=run/f'section_{number:03d}_partial'
        if partial.exists():shutil.rmtree(partial)
        partial.mkdir();shutil.copy2(detections/'detections.parquet',partial/'detections.parquet')
        for name in ('registration.csv','registration_metadata.json'):shutil.copy2(registered/name,partial/name)
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-framerate','10','-i',str(registered/'frame_%05d.jpg'),'-c:v','libx264','-preset','ultrafast','-crf','22','-pix_fmt','yuv420p',str(partial/'registered.mp4')],check=True)
        (partial/'COMPLETE').write_text('complete\n');partial.rename(target)
        for p in (extracted,registered,detections):shutil.rmtree(p,ignore_errors=True)


def read_at(path: Path, idx: int):
    cap=cv2.VideoCapture(str(path));cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,frame=cap.read();cap.release()
    if not ok:raise RuntimeError(f'Cannot read {path}, frame {idx}')
    return frame


def frames(items):
    cap=None;current=None;last=-2
    try:
        for path,idx,t,dets in items:
            if current!=path:
                if cap:cap.release()
                cap=cv2.VideoCapture(str(path));current=path;last=-2
            if idx!=last+1:cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
            ok,frame=cap.read();last=idx
            if not ok:raise RuntimeError(f'Cannot decode {path}, frame {idx}')
            yield frame,t,dets
    finally:
        if cap:cap.release()


def background(items):
    images=[]
    for k in np.unique(np.linspace(0,len(items)-1,min(21,len(items)),dtype=int)):
        path,idx,_,_=items[k];image=read_at(path,idx)
        images.append(cv2.GaussianBlur(cv2.cvtColor(cv2.resize(image,None,fx=.5,fy=.5),cv2.COLOR_BGR2GRAY),(3,3),0))
    return np.median(np.stack(images),axis=0).astype(np.uint8)


def overlap(a,b):
    l=max(a['x1'],b['x1']);t=max(a['y1'],b['y1']);r=min(a['x2'],b['x2']);bt=min(a['y2'],b['y2'])
    inter=max(0.,r-l)*max(0.,bt-t);u=(a['x2']-a['x1'])*(a['y2']-a['y1'])+(b['x2']-b['x1'])*(b['y2']-b['y1'])-inter
    return inter/u if u>0 else 0.


def solid_mask(scene: Path|None, shape):
    mask=np.zeros(shape,np.uint8)
    if scene:
        data=load_scene(scene,width=shape[1]*2,height=shape[0]*2)
        for a in data.get('areas',[]):
            if a.get('kind') in ('building','solid'):
                cv2.fillPoly(mask,[np.round(np.asarray(a['polygon'])/2).astype(np.int32)],255)
    return mask


def validate_scene(scene: Path|None, items):
    if not scene:return
    image=read_at(items[0][0],items[0][1])
    data=load_scene(scene,width=image.shape[1],height=image.shape[0])
    reference=data['reference']
    if not reference or reference.get('source_timestamp_seconds') is None:
        raise ValueError('Geometry must include the source_timestamp_seconds of its registered reference frame.')
    for folder in {item[0].parent for item in items}:
        meta_path=folder/'registration_metadata.json'
        if not meta_path.is_file():raise ValueError(f'Missing registration metadata: {meta_path}')
        meta=json.loads(meta_path.read_text())
        if abs(float(meta['reference_timestamp_seconds'])-float(reference['source_timestamp_seconds']))>.05:
            raise ValueError(f'Scene map does not match registration reference: {folder}')


def flow_shift(prev,gray,box):
    h,w=prev.shape; x1=max(0,int(box['x1']/2));y1=max(0,int(box['y1']/2));x2=min(w,int(math.ceil(box['x2']/2)));y2=min(h,int(math.ceil(box['y2']/2)))
    if x2-x1<3 or y2-y1<3:return None
    mask=np.zeros_like(prev);mask[y1:y2,x1:x2]=255
    pts=cv2.goodFeaturesToTrack(prev,40,.01,2,mask=mask)
    if pts is None or len(pts)<3:return None
    nxt,ok,_=cv2.calcOpticalFlowPyrLK(prev,gray,pts,None,winSize=(15,15),maxLevel=2)
    if nxt is None:return None
    back,ok2,_=cv2.calcOpticalFlowPyrLK(gray,prev,nxt,None,winSize=(15,15),maxLevel=2)
    if back is None:return None
    forward=nxt.reshape(-1,2);original=pts.reshape(-1,2);err=np.linalg.norm(back.reshape(-1,2)-original,axis=1)
    good=ok.ravel().astype(bool)&ok2.ravel().astype(bool)&(err<1.5)
    if good.sum()<3:return None
    delta=forward[good]-original[good];v=np.median(delta,axis=0)
    if np.median(np.linalg.norm(delta-v,axis=1))>2 or np.linalg.norm(v)>16:return None
    return float(v[0]*2),float(v[1]*2)


def proposals(gray,prev,bg,solid,existing,max_candidates=RECHECK_SETTINGS['max_motion_candidates']):
    # Brightness correction limits global exposure changes; temporal difference
    # and feature flow reduce static edges. Candidates are never output as tracks.
    valid=solid==0
    shift=float(np.median(gray[valid].astype(np.int16)-bg[valid].astype(np.int16))) if valid.any() else 0
    diff=np.abs(gray.astype(np.int16)-bg.astype(np.int16)-shift)
    temporal=cv2.absdiff(gray,prev)
    changed=((diff>=22)&(temporal>=9)&valid).astype(np.uint8)*255
    changed=cv2.morphologyEx(changed,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    changed=cv2.dilate(changed,np.ones((3,3),np.uint8))
    cont,_=cv2.findContours(changed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    out=[]
    for c in cont:
        x,y,w,h=cv2.boundingRect(c)
        if w<2 or h<2 or w>45 or h>45 or cv2.contourArea(c)<3:continue
        box={'x1':float(x*2),'y1':float(y*2),'x2':float((x+w)*2),'y2':float((y+h)*2)}
        cx=(box['x1']+box['x2'])/2;cy=(box['y1']+box['y2'])/2
        # Avoid reinspection around existing detections, including their nearby shadows.
        if any(b['x1']-25<=cx<=b['x2']+25 and b['y1']-25<=cy<=b['y2']+25 for b in existing):continue
        shift=flow_shift(prev,gray,box)
        if shift is None or np.hypot(*shift)<.6:continue
        out.append((float(cv2.contourArea(c)),box))
    return [b for _,b in sorted(out,key=lambda p:p[0],reverse=True)[:max_candidates]]


def redetect(model,frame,blobs,existing,device):
    crops=[];offsets=[];height,width=frame.shape[:2]
    for b in blobs:
        cx=(b['x1']+b['x2'])/2;cy=(b['y1']+b['y2'])/2
        side=max(128,int(max(b['x2']-b['x1'],b['y2']-b['y1'])*3))
        x1=max(0,int(cx-side/2));y1=max(0,int(cy-side/2));x2=min(width,x1+side);y2=min(height,y1+side)
        crops.append(frame[y1:y2,x1:x2]);offsets.append((x1,y1,b))
    if not crops:return []
    cfg=RECHECK_SETTINGS
    results=model.predict(crops,imgsz=cfg['image_size'],conf=cfg['confidence'],iou=cfg['iou'],classes=[0,2],device=device,verbose=False)
    accepted=[]
    for result,(ox,oy,blob) in zip(results,offsets):
        for bb in result.boxes:
            x1,y1,x2,y2=map(float,bb.xyxy[0].tolist())
            d={'class_id':int(bb.cls[0]),'confidence':float(bb.conf[0]),'x1':x1+ox,'y1':y1+oy,'x2':x2+ox,'y2':y2+oy,'source':'semantic_redetection',
               'recheck_kind':blob.get('recheck_kind','motion_candidate'),'hint_track_id':blob.get('hint_track_id')}
            cx=(d['x1']+d['x2'])/2;cy=(d['y1']+d['y2'])/2
            if not (blob['x1']-10<=cx<=blob['x2']+10 and blob['y1']-10<=cy<=blob['y2']+10):continue
            if any(overlap(d,b)>.15 for b in existing+accepted):continue
            accepted.append(d)
    return accepted


class Tracker:
    """One ByteTrack per class (pedestrian 0, vehicle 2) plus flow and recheck gates."""
    def __init__(self):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace
        class EvidenceTracker(BYTETracker):
            allowed_new=[]
            def _init_new_tracks(self,u_detection,detections,activated,refind=None):
                permitted=[i for i in u_detection if int(detections[i].idx)<len(self.allowed_new) and self.allowed_new[int(detections[i].idx)]]
                return super()._init_new_tracks(permitted,detections,activated,refind)
        # Vehicle-shaped road markings created many low-confidence false
        # tracks in the Prospect review. Use a conservative vehicle birth
        # threshold while retaining low-confidence matches for existing IDs.
        cfg=TRACKER_SETTINGS
        self.trackers={i:EvidenceTracker(IterableSimpleNamespace(track_high_thresh=cfg['high_threshold'],track_low_thresh=cfg['low_threshold'],
                         new_track_thresh=cfg['new_track_threshold'][name],track_buffer=cfg['track_buffer_frames'],match_thresh=cfg['match_threshold'],fuse_score=True)) for i,name in ((0,'pedestrian'),(2,'vehicle'))}
        self.last={};self.trails=defaultdict(lambda:deque(maxlen=40))

    def lost_track_blobs(self, solid):
        """Return predicted crop centers for recently missing established tracks."""
        blobs=[]
        for tid,last in self.last.items():
            gap=int(last.get('gap',0))
            if not 0<gap<=3:continue
            dx,dy=float(last.get('velocity_x',0.)),float(last.get('velocity_y',0.))
            box={key:float(last[key])+(dx if key in ('x1','x2') else dy)*gap for key in ('x1','y1','x2','y2')}
            cx,cy=(box['x1']+box['x2'])/2,(box['y1']+box['y2'])/2;mx,my=int(cx/2),int(cy/2)
            if mx<0 or my<0 or my>=solid.shape[0] or mx>=solid.shape[1]:continue
            if solid[my,mx]:continue
            blobs.append({**box,'hint_track_id':tid,'recheck_kind':'lost_track_prediction'})
        return blobs

    def _gate_recovery(self, candidate, solid):
        """Accept a weak crop recovery only when it is plausible for one ID.

        This OATrack-inspired gate runs before BYTETracker receives the box.  A
        candidate must agree with the class, predicted displacement, scale, and
        optional solid-area geometry of a recently observed track.  It is never
        allowed to create a new track.
        """
        cls=int(candidate['class_id']);cx=(candidate['x1']+candidate['x2'])/2;cy=(candidate['y1']+candidate['y2'])/2
        width=max(1.,candidate['x2']-candidate['x1']);height=max(1.,candidate['y2']-candidate['y1'])
        mx,my=int(cx/2),int(cy/2)
        if mx<0 or my<0 or my>=solid.shape[0] or mx>=solid.shape[1] or solid[my,mx]:return None
        plausible=[];hint=candidate.get('hint_track_id')
        for tid,last in self.last.items():
            if hint is not None and tid!=hint:continue
            if int(last['class_id'])!=cls or int(last.get('gap',0))>3:continue
            lw=max(1.,last['x2']-last['x1']);lh=max(1.,last['y2']-last['y1'])
            scale=max(width*height/(lw*lh),lw*lh/(width*height))
            if scale>2.5:continue
            distance=np.hypot(cx-last['center_x'],cy-last['center_y'])
            limit=max(24.,1.8*np.hypot(lw,lh))*(int(last.get('gap',0))+1)
            if distance<=limit:plausible.append((distance/limit+0.15*scale,tid))
        if not plausible:
            # A lost-track crop cannot be repurposed as a new object. A motion
            # candidate without an established-track hint may become a new ID
            # only after repeated same-model confirmation below.
            return None if hint is not None else candidate
        candidate['support_id']=min(plausible)[1]
        return candidate
    def step(self,frame,prev,gray,candidates,t,solid):
        allrows=[]
        for cls,tr in self.trackers.items():
            det=[dict(b) for b in candidates if b['class_id']==cls]
            gated=[]
            for candidate in det:
                if candidate.get('source')=='semantic_redetection':
                    candidate=self._gate_recovery(candidate,solid)
                    if candidate is None:continue
                gated.append(candidate)
            det=gated
            if prev is not None:
                for tid,last in list(self.last.items()):
                    if last['class_id']!=cls or last['gap']>=3:continue
                    shift=flow_shift(prev,gray,last)
                    # Static texture inside a missing box does not support a
                    # pedestrian position; keep the identity internally but
                    # do not synthesize a visible box from near-zero motion.
                    if shift is None or np.hypot(*shift)<.5:continue
                    dx,dy=shift; box={k:last[k]+(dx if k in ('x1','x2') else dy) for k in ('x1','y1','x2','y2')}
                    if any(overlap(box,b)>.1 for b in det):continue
                    # Ambiguous nearby identities can cause a pseudo-detection
                    # to update the wrong track before outputs are inspected.
                    if any(other_id!=tid and other['class_id']==cls and overlap(box,other)>.05 for other_id,other in self.last.items()):continue
                    x=int((box['x1']+box['x2'])/4);y=int((box['y1']+box['y2'])/4)
                    if x<0 or y<0 or y>=solid.shape[0] or x>=solid.shape[1] or solid[y,x]:continue
                    # Low score may update an existing track but cannot create a new one.
                    det.append({**box,'class_id':cls,'confidence':.11,'source':'optical_flow','support_id':tid})
            birth=TRACKER_SETTINGS['new_track_evidence_threshold']['vehicle' if cls==2 else 'pedestrian']
            tr.allowed_new=[b.get('source')!='optical_flow' and b.get('support_id') is None and
                            (float(b['confidence']) >= birth if b.get('source')!='semantic_redetection'
                             else b.get('semantic_rechecks',0)>=2 and float(b['confidence']) >= birth)
                            for b in det]
            tracked=tr.update(_Detections(det),frame)
            for x1,y1,x2,y2,local,conf,cid,idx in tracked:
                tid=int(cid)*1000000+int(local);idx=int(idx)
                if not 0<=idx<len(det):continue
                origin=det[idx].get('source','detector')
                if origin in ('optical_flow','semantic_redetection') and det[idx].get('support_id')!=tid:continue
                cx=(x1+x2)/2;cy=(y1+y2)/2;mx=int(cx/2);my=int(cy/2)
                if mx<0 or my<0 or my>=solid.shape[0] or mx>=solid.shape[1] or solid[my,mx]:continue
                row={'track_id':tid,'timestamp_seconds':t,'class_id':int(cid),'class_name':'pedestrian' if cls==0 else 'vehicle',
                     'confidence':float(conf),'x1':float(x1),'y1':float(y1),'x2':float(x2),'y2':float(y2),
                     'center_x':float(cx),'center_y':float(cy),'observed':origin!='optical_flow','source':origin}
                allrows.append(row)
        seen=set()
        # Suppress overlapping outputs of same class in this frame.
        kept=[]
        for row in sorted(allrows,key=lambda v:(v['observed'],v['confidence']),reverse=True):
            if any(overlap(row,p)>(.5 if row['class_id']==p['class_id'] else .7) for p in kept):continue
            kept.append(row);seen.add(row['track_id'])
            prior=self.last.get(row['track_id'],{});row['gap']=prior.get('gap',0)+1 if not row['observed'] else 0
            if row['observed'] and prior:
                row['velocity_x']=float(row['center_x'])-float(prior.get('center_x',row['center_x']))
                row['velocity_y']=float(row['center_y'])-float(prior.get('center_y',row['center_y']))
            else:
                row['velocity_x']=float(prior.get('velocity_x',0.));row['velocity_y']=float(prior.get('velocity_y',0.))
            self.last[row['track_id']]=dict(row);self.trails[row['track_id']].append((int(row['center_x']),int(row['center_y'])))
        for tid in list(self.last):
            if tid not in seen:
                self.last[tid]['gap']+=1
                if self.last[tid]['gap']>3:del self.last[tid]
        return kept


def draw(frame,rows,tracker):
    img=frame.copy()
    for r in rows:
        color=(80,200,60) if r['class_id']==0 else (255,160,50)
        pts=tracker.trails[r['track_id']]
        if len(pts)>1:
            raw=np.asarray(pts,dtype=float)
            smooth=np.array([raw[max(0,j-1):min(len(raw),j+2)].mean(axis=0) for j in range(len(raw))],dtype=np.int32)
            cv2.polylines(img,[smooth],False,color,2,cv2.LINE_AA)
        x1,y1,x2,y2=[round(r[k]) for k in ('x1','y1','x2','y2')]
        cv2.rectangle(img,(x1,y1),(x2,y2),color,2)
        cv2.putText(img,f"{'P' if r['class_id']==0 else 'V'} {r['track_id']}",(x1,max(18,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2,cv2.LINE_AA)
    return img


def refine(track_rows,items,scene):
    """Reconnect only unambiguous, appearance-supported fragments; preserve evidence."""
    data=track_table(track_rows)
    if data.empty:return data,[]
    verified=data[data.observed.astype(bool)].copy()
    context=None
    if scene:
        areas=load_scene(scene)['areas']
        context={'solids':[np.asarray(a['polygon'],dtype=np.float32) for a in areas if a['kind'] in ('building','solid')],
                 'occlusions':[np.asarray(a['polygon'],dtype=np.float32) for a in areas if a['kind']=='occlusion']}
    endpoints,candidates=link_proposals(verified,gap_limit=1.5,context=context)
    needed={(c['left'],'last') for c in candidates}|{(c['right'],'first') for c in candidates}
    descriptions={};wanted=defaultdict(list)
    for tid,side in needed:
        row=endpoints[tid][side];idx=int(row['frame_seq'])
        wanted[idx].append((tid,side,row))
    if wanted:
        for idx,(frame,_,_) in enumerate(frames(items)):
            for tid,side,row in wanted.get(idx,[]):descriptions[(tid,side)]=descriptor(frame,row)
            if idx>=max(wanted):break
    links=choose_links(candidates,descriptions)
    data=reconnect(data,links)
    before=len(data)
    data=fill_gaps(data,10,float(items[0][2]),max_gap=INTERPOLATION_MAX_GAP_SECONDS,context=context)
    if len(data)>before:
        # fill_gaps inherits source/frame_seq from its predecessor. Identify
        # additions by the synthetic frame_index it assigns instead.
        missing=data['frame_index'].eq(-1)
        data.loc[missing,'source']='interpolated'
        data.loc[missing,'frame_seq']=((data.loc[missing,'timestamp_seconds']-float(items[0][2]))*10).round().astype(int)
    return data,links


def scene_for_export(map_data):
    """Zones and gates for trajectories.json; each gate keeps its class restriction."""
    scene_export={'zones':[],'gates':[]}
    if not map_data:return scene_export
    scene_export['zones']=[{'id':str(area.get('id','area')),'name':area.get('name',area.get('label')),
                            'kind':str(area.get('kind','area')),'polygon':area.get('polygon',[])}
                           for area in map_data.get('areas',[])]
    for line in map_data.get('lines',[]):
        raw=line.get('classes',line.get('class_restriction'))
        names={'0':'pedestrian','1':'cycle','2':'vehicle'}  # numeric IDs become class names
        classes=[names.get(str(c).strip().lower(),str(c).strip().lower()) for c in (raw if isinstance(raw,list) else [raw]) if c is not None and str(c).strip()]
        if not classes and line.get('kind') in LINE_KIND_CLASSES:classes=[LINE_KIND_CLASSES[line['kind']]]
        gate={'id':str(line.get('id','line')),'name':line.get('name',line.get('label')),
              'points':line.get('points',line.get('line',[])),'classes':classes}
        if line.get('kind') is not None:gate['kind']=str(line['kind'])
        scene_export['gates'].append(gate)
    return scene_export


def export_dashboard(data,items,scene,destination):
    width=read_at(items[0][0],items[0][1]).shape[1];height=read_at(items[0][0],items[0][1]).shape[0]
    frame_counts=defaultdict(int)
    for _,_,timestamp,_ in items:frame_counts[int(timestamp)]+=1
    observed=data[data.observed.astype(bool)].copy() if len(data) else data
    counts={}
    if len(observed):
        observed['second']=observed.timestamp_seconds.astype(int)
        counts=observed.groupby(['second','class_name']).size().to_dict()
    activity=[{'second':sec,'frames':n,'pedestrian':int(counts.get((sec,'pedestrian'),0)),
               'vehicle':int(counts.get((sec,'vehicle'),0)),'cycle':0} for sec,n in sorted(frame_counts.items())]
    tracks=[]
    if len(data):
        for tid,g in data.sort_values(['track_id','timestamp_seconds']).groupby('track_id',sort=False):
            points=[{'timestamp_seconds':float(r.timestamp_seconds),'x':float(r.center_x),'y':float(r.center_y),'observed':bool(r.observed),'source':str(r.source)} for r in g.itertuples()]
            tracks.append({'track_id':int(tid),'class_name':str(g.iloc[0].class_name),'points':points})
    map_data=json.loads(scene.read_text()) if scene else None
    scene_export=scene_for_export(map_data)
    payload={'pipeline':'integrated_tracking_review','frame':{'width':width,'height':height},'scene':scene_export,
             'source_start_seconds':float(items[0][2]),'summary':{'input_tracks':int(observed.track_id.nunique()) if len(observed) else 0,'duration_seconds':len(items)/10},
             'validation':{'passed':False,'status':'unvalidated','note':'Observations are model detections, not verified ground truth.'},
             'continuity':{'status':'unvalidated','note':'Flow-supported and interpolated positions are not counted as observations.'},
             'frame_activity_by_source_second':activity,'tracks':tracks}
    if map_data:payload['registration_reference_seconds']=map_data['reference']['source_timestamp_seconds']
    destination.write_text(json.dumps(payload,separators=(',',':'))+'\n')


def run(run_dir:Path,output:Path,start:float,duration:float,scene:Path|None,model_path:Path,device:str='cpu'):
    """Track cached detections and write integrated_tracks.parquet, integrated_trajectories.json and integrated.mp4."""
    if output.exists() and any(output.iterdir()):raise FileExistsError(f'Output is not empty: {output}')
    output.mkdir(parents=True,exist_ok=True);items=sections(run_dir,start,duration);validate_scene(scene,items)
    print(f'{len(items)} cached frames; building full-frame scene background',flush=True)
    bg=background(items);solid=solid_mask(scene,bg.shape)
    from ultralytics import YOLO
    model=YOLO(str(model_path))
    cfg=RECHECK_SETTINGS;confirmations=cfg['confirmations_for_new_track']
    tracker=Tracker();rows=[];redetection_log=[];prev=None;pending=[];stats={'candidate_blobs':0,'semantic_redetections':0,'redetection_calls':0,'frames':len(items)}
    begun=time.monotonic()
    for i,(frame,t,cache) in enumerate(frames(items)):
            gray=cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame,None,fx=.5,fy=.5),cv2.COLOR_BGR2GRAY),(3,3),0)
            cand=[]
            if cache is not None:
                for r in cache.itertuples():
                    if int(r.class_id) not in (0,2):continue
                    x=int(float(r.center_x)/2);y=int(float(r.center_y)/2)
                    if 0<=x<solid.shape[1] and 0<=y<solid.shape[0] and solid[y,x]:continue
                    cand.append({'class_id':int(r.class_id),'confidence':float(r.confidence),'x1':float(r.x1),'y1':float(r.y1),'x2':float(r.x2),'y2':float(r.y2),'source':'detector'})
            cand=_nms(cand,.5)
            extra=[]
            if prev is not None:
                fresh=proposals(gray,prev,bg,solid,cand) if i%cfg['motion_proposal_every_frames']==0 else []
                stats['candidate_blobs']+=len(fresh)
                # Consecutive semantic rechecks let ByteTrack confirm a new
                # object; a single isolated crop detection must not become one.
                candidates_to_check=[(b,age+1) for b,age in pending if age<confirmations]
                candidates_to_check += [(b,0) for b in fresh if not any(overlap(b,q[0])>.1 for q in candidates_to_check)]
                candidates_to_check += [(b,0) for b in tracker.lost_track_blobs(solid)
                                        if not any(overlap(b,q[0])>.1 for q in candidates_to_check)]
                candidates_to_check=candidates_to_check[:cfg['max_crops_per_frame']]
                pending=[]
                if candidates_to_check:
                    stats['redetection_calls']+=1
                    extra=redetect(model,frame,[q[0] for q in candidates_to_check],cand,device)
                    stats['semantic_redetections']+=len(extra)
                    for d in extra:
                        matches=[(overlap(d,b),age) for b,age in candidates_to_check]
                        age=max(matches,key=lambda x:x[0])[1] if matches else 0
                        d['semantic_rechecks']=age+1
                        redetection_log.append({'timestamp_seconds':float(t),**d})
                        if age<confirmations:pending.append((d,age))
            result=tracker.step(frame,prev,gray,_nms(cand+extra,.5),t,solid)
            for row in result:
                row.update(frame_seq=i,frame_index=i,filename='',detection_id=-1,bottom_center_x=row['center_x'],bottom_center_y=row['y2'])
            rows.extend(result)
            prev=gray
            if i%50==0:print(f'Frame {i}/{len(items)}; semantic recoveries {stats["semantic_redetections"]}',flush=True)
    data,links=refine(rows,items,scene)
    stats['integrated_reconnections']=len(links)
    data.to_parquet(output/'integrated_tracks.parquet',index=False)
    export_dashboard(data,items,scene,output/'integrated_trajectories.json')
    # Render after reconnection so a linked identity uses one ID throughout.
    frame_shape=read_at(items[0][0],items[0][1]).shape
    temp=output/'integrated_temporary.mp4'
    writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),10,(frame_shape[1],frame_shape[0]))
    if not writer.isOpened():raise RuntimeError('Cannot create tracking overlay video')
    by_frame={int(k):g.to_dict('records') for k,g in data.groupby('frame_seq')} if len(data) else {}
    history=defaultdict(lambda:deque(maxlen=40))
    from types import SimpleNamespace
    try:
        for i,(frame,_,_) in enumerate(frames(items)):
            current=by_frame.get(i,[])
            for r in current:history[int(r['track_id'])].append((int(r['center_x']),int(r['center_y'])))
            visible=[r for r in current if r.get('source')!='interpolated']
            writer.write(draw(frame,visible,SimpleNamespace(trails=history)))
    finally:
        writer.release()
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(temp),'-c:v','libx264','-preset','ultrafast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(output/'integrated.mp4')],check=True)
    temp.unlink()
    (output/'semantic_redetection_debug.json').write_text(json.dumps(redetection_log,indent=2)+'\n')
    stats['elapsed_seconds']=round(time.monotonic()-begun,2);stats['source_start']=start;stats['source_duration']=duration;stats['models']={'semantic_redetection':str(model_path),'detections':'cached per-section tiled detections'};stats['scene']=str(scene) if scene else None
    stats['code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    stats['model_sha256']=hashlib.sha256(model_path.read_bytes()).hexdigest()
    for name in ('run_manifest.json','cache_manifest.json'):
        if (run_dir/name).is_file():stats['input_manifest']=json.loads((run_dir/name).read_text());break
    (output/'run_report.json').write_text(json.dumps(stats,indent=2)+'\n');print(json.dumps(stats,indent=2),flush=True)
