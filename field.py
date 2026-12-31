"""Pixel classification and annotation-only localization benchmark."""
import numpy as np, json, csv
from pathlib import Path
from PIL import Image
from scipy.ndimage import uniform_filter
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix
out=Path('results');out.mkdir(exist_ok=True)
def save(name,head,rows):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(head.split());w.writerows(rows)
def growth():
    rows=[];skip=0
    fs=sorted(Path('SRD-YOLO/data').rglob('*.json'))
    for f in fs:
        doc=json.loads(f.read_text(encoding='utf8'))
        a=doc['shapes']
        for i,b in enumerate(a):
            if b['shape_type']!='rectangle' or b['label'].lower()=='corn':continue
            p=a[i+1] if i+1<len(a) else {}
            if p.get('shape_type')!='point' or p['label']!='1':
                skip+=1;continue
            x,y=p['points'][0];u,v=np.array(b['points'])
            if not (np.minimum(u,v)<=[x,y]).all() or not (np.maximum(u,v)>=[x,y]).all() or min(abs(u-v))==0:
                skip+=1;continue
            c=(u+v)/2; d=np.linalg.norm(c-[x,y])
            rows.append([f.name,i,b['label'],*c,x,y,d,d/np.linalg.norm(u-v),doc['imageWidth'],doc['imageHeight']])
    save('points','file index label cx cy x y error_px relative width height',rows)
    print(len(fs),len(rows),skip,set(tuple(r[-2:]) for r in rows))
    for k in ['all','light','night']+sorted(set(r[2] for r in rows)):
        a=np.array([r[7:9] for r in rows if k=='all' or k in r[0] or k==r[2]])
        print(k,len(a),a.mean(0),np.median(a,0),np.percentile(a[:,0],90),sum(a[:,0]>10))
def pixels():
    rng=np.random.default_rng(42)
    data=[];counts=[]
    for p in sorted(Path('Peanut-dataset/images').glob('*.jpg')):
        im=Image.open(p).convert('RGB')
        m=Image.open(p.parents[1]/'labels'/(p.stem+'.png')).convert('RGB')
        assert im.size==m.size
        colors={c:n for n,c in m.getcolors(100)}
        assert set(colors)<={(0,0,0),(255,0,0),(0,255,0)}
        counts.append([p.stem,*[colors.get(c,0) for c in [(0,0,0),(0,255,0),(255,0,0)]]])
        a=np.array(im.resize((160,120),Image.Resampling.BOX),dtype=np.float32)/255
        b=np.array(m.resize((160,120),Image.Resampling.NEAREST))
        y=(b[:,:,1]>0).astype(int)+2*(b[:,:,0]>0)
        features=[a,a/(a.sum(2,keepdims=True)+.001)]
        for k in (5,15):
            avg=uniform_filter(a,(k,k,1))
            features.extend([avg,uniform_filter(a*a,(k,k,1))-avg*avg])
        X=np.concatenate(features,2).reshape(y.size,-1)
        data.append((X,y.ravel()))
    assert len(data)==400
    save('pixels','id background crop weed',counts)
    print('pixel shares',np.sum(np.array(counts)[:,1:].astype(float),0)/(400*960*720))
    test=set(rng.choice(400,80,replace=False)); train=[];val=[]
    for i,(x,y) in enumerate(data):
        if i in test:val.append((i,x,y))
        else:
            j=rng.choice(len(y),400,replace=False);train.append((x[j],y[j]))
    X,Y=map(np.concatenate,zip(*train));rows=[]
    for dim in [6,18]:
        model=ExtraTreesClassifier(n_estimators=40,min_samples_leaf=4,random_state=42,n_jobs=3).fit(X[:,:dim],Y)
        C=np.zeros((3,3),int)
        for i,x,y in val:
            pred=model.predict(x[:,:dim]);c=confusion_matrix(y,pred,labels=[0,1,2]);C+=c
            rows.append([dim,counts[i][0],*c.ravel()])
            if dim==18 and i in sorted(test)[:8]:
                for t,z in [('truth',y),('pred',pred)]:
                    Image.fromarray(np.array([[0,0,0],[0,255,0],[255,0,0]],np.uint8)[z.reshape(120,160)]).save(out/f'{i+1:04}_{t}.png')
        print(dim,C,'IoU',C.diagonal()/(C.sum(0)+C.sum(1)-C.diagonal()),'weed P,R',C[2,2]/C.sum(0)[2],C[2,2]/C.sum(1)[2])
    save('pixel_test','dim id bg_bg bg_crop bg_weed crop_bg crop_crop crop_weed weed_bg weed_crop weed_weed',rows)
if __name__=='__main__':growth();pixels()
