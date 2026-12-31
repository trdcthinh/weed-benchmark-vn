from field import save
import numpy as np, hashlib
from pathlib import Path
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from sklearn.model_selection import train_test_split
from collections import Counter
def read(p):
    with Image.open(p) as im:
        im.draft('RGB',(64,64))
        a=np.asarray(im.convert('RGB').resize((48,48)),dtype=float)/255
    h=hashlib.sha256(a.tobytes()).hexdigest()
    x=np.concatenate([np.histogram(t,16,(0,1))[0]/2304 for t in a.transpose(2,0,1)])
    m=a.reshape(6,8,6,8,3)
    return h,np.r_[x,m.mean((1,3)).flatten(),m.std((1,3)).flatten()]
metrics=[];predictions=[];data={};seen={};rejected=[]
for d in ['radish','lettuce','corn']:
    xs=[];ys=[];files=[]
    for p in sorted(Path('weed-datasets',d+' weed datasets').glob('*/*')):
        try:h,x=read(p)
        except OSError as e:rejected.append([str(p),str(e)]);continue
        if h in seen:rejected.append([str(p),seen[h]]);continue
        seen[h]=str(p)
        xs.append(x);ys.append(p.parent.name);files.append(str(p))
    print(d,Counter(ys),len(rejected),flush=True)
    tr,te=train_test_split(np.arange(len(ys)),stratify=ys,test_size=.2,random_state=42)
    data[d]=np.array(xs),np.array(ys),np.array(files),tr,te
    model=ExtraTreesClassifier(n_estimators=120,n_jobs=3,random_state=42).fit(np.array(xs)[tr],np.array(ys)[tr])
    for target in [d]+(['radish'] if d=='lettuce' else []):
        X,Y,F,_,idx=data[target]
        y=Y[idx];pred=model.predict(X[idx])
        if target!=d:y=np.where(y=='weed','weed',d)
        for name,z in [('majority',np.repeat(Counter(np.array(ys)[tr]).most_common(1)[0][0],len(y))),('trees',pred)]:
            row=[d,target,name,len(tr),len(y),accuracy_score(y,z),f1_score(y,z,average='macro')]
            print(row,confusion_matrix(y,z),flush=True);metrics.append(row)
        predictions.extend(zip([d]*len(y),F[idx],y,pred))
    save('classification','train test method n_train n_test accuracy macro_f1',metrics)
    save('predictions','source path label prediction',predictions)
    save('excluded','path reason_or_duplicate',rejected)
