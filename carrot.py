from field import *
def pixels():
    rng=np.random.default_rng(42)
    data=[];counts=[]
    for p in sorted(Path('dataset/images').glob('*.png')):
        im=Image.open(p).convert('RGB')
        m=Image.open(p.parents[1]/'annotations'/(p.stem.replace('_image','_annotation')+'.png')).convert('RGB')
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
    assert len(data)==60
    save('cw_pixels','id background crop weed',counts)
    print('pixel shares',np.sum(np.array(counts)[:,1:].astype(float),0)/(sum(sum(r[1:]) for r in counts)))
    test={i-1 for i in [1,3,4,9,10,13,15,21,22,26,29,30,32,35,39,44,47,48,54,60]}; train=[];val=[]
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
        print(dim,C,'IoU',C.diagonal()/(C.sum(0)+C.sum(1)-C.diagonal()),'weed P,R',C[2,2]/C.sum(0)[2],C[2,2]/C.sum(1)[2])
    save('cw_pixel_test','dim id bg_bg bg_crop bg_weed crop_bg crop_crop crop_weed weed_bg weed_crop weed_weed',rows)
if __name__=='__main__':pixels()
