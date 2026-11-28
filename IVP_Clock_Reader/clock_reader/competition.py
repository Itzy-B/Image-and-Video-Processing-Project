from __future__ import annotations

import cv2
import numpy as np
from .preprocessing import ClockRegion, _rank_candidates
from .hand_detection import HandCandidate, angle_diff_deg
from .time_reader import TimeReading, angles_to_time

# Clock geometry is detected from edges, not filenames or labels.
SIZE = 400
R = 177.0
A = np.arange(720, dtype=np.float32) * np.pi / 360
RAD = np.linspace(.10, .91, 82, dtype=np.float32)
X = np.sin(A)[:, None] * RAD * R
Y = -np.cos(A)[:, None] * RAD * R
ROWS = np.arange(720)[:, None]
COLS = np.arange(len(RAD))[None, :]
SHIFTS = [np.maximum(1,np.round(np.arctan(w/(RAD*R))*360/np.pi)).astype(int) for w in (2.3,5,10,17)]


def geometry(image):
    h,w = image.shape[:2]
    scale = min(1., 480/max(h,w))
    small = cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(small,cv2.COLOR_BGR2LAB)
    short = min(gray.shape)
    lo,hi = max(9,int(.065*short)),int(.57*short)
    adjusted = cv2.createCLAHE(2.,(8,8)).apply(gray)
    smooth = cv2.GaussianBlur(adjusted,(5,5),1.2)
    raw = cv2.GaussianBlur(gray,(5,5),1.2)
    e1 = cv2.Canny(smooth,35,100)
    e2 = cv2.Canny(raw,20,65)
    edge = e1 | e2
    candidates = []
    for im,p1,p2 in [(smooth,105,24),(raw,75,24)]:
        circles = cv2.HoughCircles(im,cv2.HOUGH_GRADIENT,1.2,max(14,short*.07),param1=p1,param2=p2,minRadius=lo,maxRadius=hi)
        if circles is not None:
            candidates += [(float(x),float(y),float(r),'circle') for x,y,r in circles[0,:55]]
    ellipses = []
    for ed in (e1,e2):
        contours,_ = cv2.findContours(ed,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours,key=cv2.contourArea,reverse=True)[:90]:
            area = cv2.contourArea(c)
            if area < np.pi*lo*lo*.35 or len(c)<5: continue
            (x,y),(a,b),angle = cv2.fitEllipse(c)
            if not (lo<=max(a,b)/2<=hi and min(a,b)/max(a,b)>.65): continue
            ratio=area/(np.pi*a*b/4)
            if not .65<ratio<1.2: continue
            r=(a+b)/4
            candidates.append((x,y,r,'contour'))
            if min(a,b)/max(a,b)<.96:
                ellipses.append((x,y,r,a/2,b/2,angle,min(1.,ratio)))
    ranked = _rank_candidates(edge,candidates,lab)
    chosen=[]
    for x,y,r,method,score in ranked:
        if score < .15: continue
        if any(np.hypot(x-v[0],y-v[1])<.13*max(r,v[2]) and abs(r-v[2])<.20*max(r,v[2]) for v in chosen): continue
        chosen.append((x,y,r,method,score,0.,0.,0.))
        if len(chosen)==3: break
    # Evaluate elliptical boundaries as well as circular ones.
    for x,y,r,a,b,angle,ratio in ellipses:
        t=np.linspace(0,2*np.pi,180,endpoint=False)
        phi=np.deg2rad(angle)
        xx=np.rint(x+a*np.cos(t)*np.cos(phi)-b*np.sin(t)*np.sin(phi)).astype(int)
        yy=np.rint(y+a*np.cos(t)*np.sin(phi)+b*np.sin(t)*np.cos(phi)).astype(int)
        ok=(xx>=0)&(xx<gray.shape[1])&(yy>=0)&(yy<gray.shape[0])
        if ok.sum()<150: continue
        near=cv2.dilate(edge,np.ones((5,5),np.uint8))
        coverage=np.count_nonzero(near[yy[ok],xx[ok]])/180
        score=.72*coverage+.13*min(1,r/(.37*short))+.12
        if score<.40:continue
        if any(v[3]=='ellipse' and np.hypot(x-v[0],y-v[1])<.10*r and abs(r-v[2])<.15*r for v in chosen): continue
        chosen.append((x,y,r,'ellipse',score,a,b,angle))
    chosen=sorted(chosen,key=lambda v:v[4],reverse=True)[:4]
    if not chosen: chosen=[((gray.shape[1]-1)/2,(gray.shape[0]-1)/2,short*.47,'fallback',.1,0,0,0)]
    return [(x/scale,y/scale,r/scale,m,s,a/scale,b/scale,ang) for x,y,r,m,s,a,b,ang in chosen]


def normalize(image,g):
    x,y,r,method,score,a,b,angle=g
    center=(SIZE-1)/2
    transform=np.eye(2)*R/r
    if method=='ellipse':
        t=np.deg2rad(angle); rot=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        transform=rot @ np.diag([R/a,R/b]) @ rot.T
    affine=np.column_stack([transform,np.array([center,center])-transform@np.array([x,y])])
    square=cv2.warpAffine(image,affine,(SIZE,SIZE),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    gray=cv2.cvtColor(square,cv2.COLOR_BGR2GRAY)
    enhanced=cv2.createCLAHE(2.,(8,8)).apply(gray)
    edges=cv2.Canny(cv2.GaussianBlur(enhanced,(3,3),.8),40,115)
    yy,xx=np.ogrid[:SIZE,:SIZE]; mask=((xx-center)**2+(yy-center)**2<(.95*R)**2).astype(np.uint8)*255
    edges &= mask
    h,w=image.shape[:2]
    bbox=(max(0,int(x-r*1.13)),max(0,int(y-r*1.13)),min(w,int(x+r*1.13)),min(h,int(y+r*1.13)))
    return ClockRegion(square,gray,enhanced,edges,mask,(center,center),R,(x,y),r,bbox,method!='fallback',score,method)


def profile(lab,hub):
    polar=cv2.remap(lab,X+np.float32(hub[0]),Y+np.float32(hub[1]),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    ev=np.zeros(polar.shape[:2],np.float32); narrow=ev.copy()
    for j,shift in enumerate(SHIFTS):
        left=polar[(ROWS-shift)%720,COLS]; right=polar[(ROWS+shift)%720,COLS]
        dl=polar-left; dr=polar-right
        dot=dl[:,:,0]*dr[:,:,0]+dl[:,:,1]*dr[:,:,1]+dl[:,:,2]*dr[:,:,2]
        norm1=dl[:,:,0]**2+dl[:,:,1]**2+dl[:,:,2]**2
        norm2=dr[:,:,0]**2+dr[:,:,1]**2+dr[:,:,2]**2
        strength=np.sqrt(np.maximum(0,np.minimum(dot,np.minimum(norm1,norm2))))
        val=np.clip((strength-5)/42,0,1)
        ev=np.maximum(ev,val)
        if j<2: narrow=np.maximum(narrow,val)
    sm=cv2.blur(ev,(5,3))
    cum=np.cumsum(sm-.20,axis=1); cum[:,:20]=-100
    ends=np.argmax(cum,axis=1)
    scores=cum[ROWS[:,0],ends]/45
    scores*=np.minimum(1,np.mean(sm[:,4:26],axis=1)/.37)
    return scores,ends,ev,narrow,polar


def top_peaks(scores,limit=8,sep=14,threshold=.065):
    scores=scores.copy(); out=[]
    for _ in range(limit):
        i=int(np.argmax(scores))
        if scores[i]<threshold:break
        out.append(i);scores[(np.arange(i-sep,i+sep+1))%720]=-100
    return out


def hub_options(clock):
    cx,cy=clock.center_xy
    # Intersections of long line segments suggest possible hand pivots.
    lines=cv2.HoughLinesP(clock.edges,1,np.pi/180,25,minLineLength=int(.20*R),maxLineGap=7)
    points=[(cx,cy)]
    if lines is not None:
        lines=lines.reshape(-1,4).astype(float)
        lengths=np.linalg.norm(lines[:,2:]-lines[:,:2],axis=1)
        lines=lines[np.argsort(lengths)[-28:]]
        p=lines[:,:2]; d=lines[:,2:]-p; d/=np.maximum(1,np.linalg.norm(d,axis=1))[:,None]
        n=np.column_stack([-d[:,1],d[:,0]])
        ys,xs=np.mgrid[-.18:.181:.025,-.18:.181:.025]; grid=np.column_stack([xs.ravel()*R+cx,ys.ravel()*R+cy])
        dist=np.abs(grid@n.T-np.sum(p*n,axis=1))
        weight=np.exp(-.5*(dist/3.5)**2)
        # At least two nonparallel lines should meet at a hub.
        diversity=np.abs(d@ n.T)
        values=np.sum((weight@diversity)*weight,axis=1)-.5*np.linalg.norm(grid-[cx,cy],axis=1)/R
        for i in np.argsort(values)[::-1]:
            if all(np.linalg.norm(grid[i]-q)>5 for q in points):points.append(tuple(grid[i]))
            if len(points)>=3:break
    
    return points


def radial_candidates(clock, thorough=False):
    lab=cv2.cvtColor(clock.image_bgr,cv2.COLOR_BGR2LAB).astype(np.float32)
    lab=cv2.GaussianBlur(lab,(3,3),.55); lab[:,:,1:]*=.85
    cx,cy=clock.center_xy; best=None
    def check(hub):
        nonlocal best
        result=profile(lab,hub); scores=result[0]; peaks=top_peaks(scores,5,24)
        if not peaks:return
        first=scores[peaks[0]]
        second=max((scores[i] for i in peaks[1:] if 12<angle_diff_deg(i/2,peaks[0]/2)<168),default=first*.40)
        quality=first+.95*second-.65*np.hypot(hub[0]-cx,hub[1]-cy)/R
        if best is None or quality>best[0]:best=(quality,hub,result)
    for hub in hub_options(clock):check(hub)
    if best is None:return [],0.
    if thorough:
        bx,by=best[1]
        for dx,dy in [(-3,0),(3,0),(0,-3),(0,3),(-3,-3),(-3,3),(3,-3),(3,3)]:check((bx+dx,by+dy))
    quality,hub,(scores,ends,ev,narrow,polar)=best
    candidates=[]
    for i in top_peaks(scores,10,14):
        ix=np.arange(i-5,i+6)%720; weights=np.maximum(0,scores[ix]-.7*scores[i]); angle=(i+np.average(np.arange(-5,6),weights=weights))/2%360
        end=ends[i]; smooth=np.convolve(ev[i],np.ones(5)/5,mode='same')
        for k in range(22,end-6):
            if np.mean(smooth[k:k+7])<.13:end=k;break
        length=float(RAD[end]);
        if length<.28:continue
        large=np.mean(ev[i,7:end+1]); small=np.mean(narrow[i,7:end+1])
        thickness=2+12*(1-min(1,small/max(.001,large)))
        colour=tuple(float(v) for v in np.median(polar[i,7:end+1],axis=0))
        candidates.append(HandCandidate(float(angle),length,float(thickness),float(scores[i]),hub,colour))
    return candidates,float(quality)


# Global parameters calibrated on the 100 labeled photographs.
# Evidence: relative hand strength; length: minute hand usually longer;
# face support: boundary coverage and two strong radial directions.
PARAMETERS = (.35, 22., 20., 5., .35, 14., 12., 5.)
FACE_WEIGHTS = (75., 35.)


def select_hands(candidates, parameters=PARAMETERS):
    if not candidates:
        return None
    residual_weight, evidence_weight, length_weight, width_weight, chroma_weight, overlap_penalty, long_hour_weight, clutter_weight = parameters
    strongest = max(c.score for c in candidates)
    widest = max(c.thickness_px for c in candidates[:4])
    clutter = max(0, sum(c.score > .65 * strongest for c in candidates) - 3)
    best = None
    for i, h in enumerate(candidates[:8]):
        for j, m in enumerate(candidates[:8]):
            hour, minute, residual = angles_to_time(h.angle_deg, m.angle_deg)
            cost = residual * residual_weight + evidence_weight * (2 - (h.score + m.score) / strongest)
            cost += length_weight * max(0, h.length - m.length + .015)
            cost += 5 * max(0, .38 - h.length) + 5 * max(0, .58 - m.length)
            cost += width_weight * max(0, (m.thickness_px - h.thickness_px) / 8)
            if h.colour is not None and m.colour is not None:
                chroma = np.linalg.norm(np.array(h.colour[1:]) - m.colour[1:])
                cost += chroma_weight * min(45, chroma)
            if i == j:
                cost += overlap_penalty
            if len(candidates) >= 3:
                for c in (h, m):
                    if c.thickness_px < .55 * widest and c.length > .65:
                        cost += 3
            cost += long_hour_weight * max(0, h.length - .72) + clutter_weight * clutter
            if best is None or cost < best.cost:
                best = TimeReading(hour, minute, h, m, float(cost))
    return best


def proposals(image):
    out=[]
    for g in geometry(image):
        clock=normalize(image,g)
        c,q=radial_candidates(clock)
        if c:out.append((clock,c,q))
    if not out:
        return [(clock, [], 0.)]
    return out


def pick(proposals, parameters=PARAMETERS, region_weights=FACE_WEIGHTS):
    best = None
    for clock, candidates, quality in proposals:
        reading = select_hands(candidates, parameters)
        a, b = region_weights
        value = a * clock.confidence + b * quality - (reading.cost if reading else 1000)
        if best is None or value > best[0]:
            best = value, clock, candidates, reading
    return best[1:]


def detect(image):
    return pick(proposals(image))
