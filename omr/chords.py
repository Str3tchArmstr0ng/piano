# finds and reads the short words above each staff (chord symbols), using the PP-OCR text models (Apache-2.0)
import numpy as np,cv2,json,onnxruntime as ort
_s={}
def _m(n):
    if n not in _s:_s[n]=ort.InferenceSession(n)
    return _s[n]
def find(img,limit=1600):
    h,w=img.shape[:2];k=min(1.6,limit/max(h,w));H=max(32,round(h*k/32)*32);W=max(32,round(w*k/32)*32)
    x=cv2.resize(img,(W,H)).astype(np.float32)/255;x=((x-.5)/.5).transpose(2,0,1)[None]
    s=_m(DET);p=s.run(None,{s.get_inputs()[0].name:x})[0][0,0]
    m=(p>.3).astype(np.uint8);m=cv2.dilate(m,np.ones((2,2),np.uint8));o=[]
    for c in cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
        (cx,cy),(a,b),t=cv2.minAreaRect(c)
        if min(a,b)<3:continue
        q=np.zeros_like(m);cv2.drawContours(q,[c],-1,1,-1)
        if p[q>0].mean()<.5:continue
        while t>45:a,b=b,a;t-=90
        while t<-45:a,b=b,a;t+=90
        d=a*b*1.6/(2*(a+b));o.append((cx*w/W,cy*h/H,(a+2*d)*w/W,(b+2*d)*h/H,t))
    return o
def crop(img,b):
    cx,cy,w,h,t=b;M=cv2.getRotationMatrix2D((cx,cy),t,1);M[0,2]+=w/2-cx;M[1,2]+=h/2-cy
    return cv2.warpAffine(img,M,(max(4,round(w)),max(4,round(h))),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
def text(c):
    h,w=c.shape[:2];W=max(48,int(np.ceil(48*w/h)));x=cv2.resize(c,(W,48)).astype(np.float32)/255;x=((x-.5)/.5).transpose(2,0,1)
    if W<320:x=np.pad(x,((0,0),(0,0),(0,320-W)))
    s=_m(REC);p=s.run(None,{s.get_inputs()[0].name:x[None]})[0][0];i=p.argmax(1);o='';q=[];pos=[];last=0
    for t,j in enumerate(i):
        if j and j!=last:o+=CH[j-1] if j-1<len(CH) else ' ';q.append(p[t,j]);pos.append((t+.5)/len(i)*max(W,320)/W)
        last=j
    return o,float(np.mean(q)) if q else 0,pos
def words(path):
    img=cv2.imread(path);r=[]
    for b in find(img):
        o,q,pos=text(crop(img,b))
        if o.strip():r.append({'t':o,'q':round(q,2),'x':b[0],'y':b[1],'w':b[2],'h':b[3],'a':b[4],'p':[round(v,3) for v in pos]})
    return r
