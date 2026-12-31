"""Offline crop exclusion experiment. Run from the project root."""
from pathlib import Path
import csv
import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix

OUT = Path('guard')
OUT.mkdir(exist_ok=True)
RADII = (0, 1, 2, 3, 5)
SCORES = (0, .5, .6, .7)
EXAMPLES = ('0025', '0030', '0033')

def features(a):
    parts = [a, a/(a.sum(2,keepdims=True)+.001)]
    for k in (5,15):
        avg = uniform_filter(a,(k,k,1))
        parts.extend([avg, uniform_filter(a*a,(k,k,1))-avg*avg])
    return np.concatenate(parts,2).reshape(-1,18)

def split(peanut):
    rng = np.random.default_rng(42)
    root = Path('Peanut-dataset' if peanut else 'dataset')
    paths = sorted((root/'images').glob('*.jpg' if peanut else '*.png'))
    assert len(paths) == (400 if peanut else 60), root
    test = set(rng.choice(400,80,replace=False)) if peanut else {
        i-1 for i in [1,3,4,9,10,13,15,21,22,26,29,30,32,35,39,44,47,48,54,60]}
    train, val = [], []
    for i,p in enumerate(paths):
        mask = (root/'labels'/p.with_suffix('.png').name if peanut else
                root/'annotations'/p.name.replace('_image','_annotation'))
        a = np.array(Image.open(p).convert('RGB').resize((160,120),Image.Resampling.BOX),np.float32)/255
        b = np.array(Image.open(mask).convert('RGB').resize((160,120),Image.Resampling.NEAREST))
        y = ((b[:,:,1]>0).astype(int)+2*(b[:,:,0]>0)).ravel()
        x = features(a)
        if i in test:
            val.append((p.stem,x,y))
        else:
            j = rng.choice(len(y),400,replace=False)
            train.append((x[j],y[j]))
    return (*map(np.concatenate,zip(*train)),val)

def distance(z):
    if not np.any(z==1):
        return np.full(z.size,np.inf)
    return distance_transform_edt((z!=1).reshape(120,160)).ravel()

def maps(name,z,d):
    # Discrete decision maps, never used for scoring.
    palette = np.array([[22,36,49],[80,192,127],[255,207,65],[47,102,157],[255,89,91]],np.uint8)
    for r in RADII:
        labels = z.copy()
        labels[(z==0)&(d<=r)] = 3
        labels[(z==2)&(d<=r)] = 4
        Image.fromarray(palette[labels.reshape(120,160)]).save(OUT/f'{name}_r{r}.png')

def run(key,writer,summary):
    peanut = key=='peanut'
    X,Y,val = split(peanut)
    model = ExtraTreesClassifier(n_estimators=40,min_samples_leaf=4,random_state=42,n_jobs=3).fit(X,Y)
    reference = Path('results')/('pixel_test.csv' if peanut else 'cw_pixel_test.csv')
    with reference.open() as f:
        expected = {v[1]:list(map(int,v[2:])) for v in csv.reader(f) if v[0]=='18'}
    assert set(expected)=={item[0] for item in val}
    totals = {}
    for name,x,y in val:
        prob = model.predict_proba(x)
        z = prob.argmax(1)
        assert confusion_matrix(y,z,labels=[0,1,2]).ravel().tolist()==expected[name], name
        d = distance(z)
        if peanut and name in EXAMPLES:
            maps(name,z,d)
        for t in SCORES:
            for r in RADII:
                keep = (z==2)&(prob[:,2]>=t)&(d>r)
                counts = np.r_[np.bincount(y[keep],minlength=3),sum(y==1),sum(y==2)]
                writer.writerow([key,name,t,r,*counts])
                totals[t,r] = totals.get((t,r),0)+counts
    for (t,r),(bg,c,w,nc,nw) in totals.items():
        assert c<=totals[t,0][1] and w<=totals[t,0][2]
        summary.writerow([key,t,r,bg,c,w,nc,nw,w/(bg+c+w) if bg+c+w else '',w/nw,c/nc,
                          1-c/totals[0,0][1],w/totals[0,0][2]])
    print(key,len(val),'baseline matrices verified')

if __name__=='__main__':
    with (OUT/'per_image.csv').open('w',newline='') as a,(OUT/'summary.csv').open('w',newline='') as b:
        w,s = csv.writer(a),csv.writer(b)
        cols = 'threshold radius_px bg_selected crop_selected weed_selected crop_total weed_total'.split()
        w.writerow(['dataset','image',*cols])
        s.writerow(['dataset',*cols,'precision','recall','crop_error_rate','crop_error_reduction','weed_retention'])
        for dataset in ('cwfid','peanut'):
            run(dataset,w,s)
