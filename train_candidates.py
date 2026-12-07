"""Offline candidates. Keep experimental weights separate from the deployed models."""
from pathlib import Path
import csv, io, json, zipfile
import numpy as np
import joblib
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold,cross_val_predict

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'models'/'candidates'

def report(name,y,p):
    scores=classification_report(y,p,output_dict=True,zero_division=0)
    print(name,scores['accuracy'],scores['macro avg']['f1-score'],flush=True)
    (OUT/(name+'.json')).write_text(json.dumps(scores,indent=2))

def text_model():
    rows=list(csv.DictReader((ROOT/'data/benchmark/emotion_benchmark.csv').open(encoding='utf-8-sig')))
    x=[r['text'] for r in rows]
    y=[r['emotion'] for r in rows]
    groups=[''.join(c for c in s.lower() if c.isalnum()) for s in x]
    folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x,y,groups))
    model=make_pipeline(TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True),SVC(kernel='linear',C=2,class_weight='balanced'))
    report('text_cv',y,cross_val_predict(model,x,y,cv=folds))
    joblib.dump(model.fit(x,y),OUT/'text.joblib')

def features(audio,sr):
    from scipy.fft import dct
    from scipy.signal import resample_poly
    import math
    if audio.ndim==2: audio=audio.mean(1)
    g=math.gcd(sr,16000)
    a=resample_poly(audio,16000//g,sr//g)
    frames=np.lib.stride_tricks.sliding_window_view(a,400)[::160]
    energy=np.mean(frames**2,axis=1)
    keep=energy>max(energy.max()*.001,1e-12)
    if not keep.any():raise ValueError('No audible signal')
    frames=frames[keep]
    power=abs(np.fft.rfft(frames*np.hanning(400),512))**2
    edges=np.unique(np.round(np.geomspace(1,257,49)).astype(int))-1
    bands=np.add.reduceat(power,edges,axis=1)
    cep=dct(np.log(bands+1e-9),norm='ortho',axis=1)[:,:24]
    corr=np.fft.irfft(power,axis=1)
    lag=corr[:,35:241].argmax(1)+35
    strength=corr[np.arange(len(lag)),lag]/(corr[:,0]+1e-12)
    f=np.column_stack([cep,16000/lag,strength,np.mean(np.diff(np.signbit(frames)),axis=1)])
    return np.r_[f.mean(0),f.std(0),np.percentile(f,[10,50,90],axis=0).flatten(),np.abs(np.diff(f,axis=0,prepend=f[:1])).mean(0)]

def voice():
    import soundfile as sf
    labels='neutral calm joy sadness anger fear disgust surprise'.split()
    x=[];y=[];actors=[]
    with zipfile.ZipFile(Path.home()/'Downloads/Audio_Speech_Actors_01-24.zip') as z:
        for name in z.namelist():
            if not name.lower().endswith('.wav'):continue
            parts=Path(name).stem.split('-')
            x.append(features(*sf.read(io.BytesIO(z.read(name)),dtype='float32')))
            y.append(labels[int(parts[2])-1])
            actors.append(int(parts[-1]))
    x,y,actors=map(np.asarray,(x,y,actors))
    test=actors>=21
    assert set(y[test])==set(y[~test])==set(labels)
    print(len(x),test.sum(),flush=True)
    def fit(target):
        return make_pipeline(StandardScaler(),SVC(C=8,class_weight='balanced')).fit(x[~test],target[~test])
    merge=lambda v:np.where(v=='calm','neutral',v)
    model=fit(y)
    pred=model.predict(x[test])
    report('voice8',y[test],pred)
    report('voice8_merged',merge(y[test]),merge(pred))
    report('voice7_control',merge(y[test]),fit(merge(y)).predict(x[test]))
    joblib.dump(model,OUT/'voice8.joblib')

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    text_model()
    voice()

