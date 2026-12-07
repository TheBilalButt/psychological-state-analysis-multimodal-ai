"""Independent research experiments. Never overwrite deployed models."""
from train_candidates import *
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.feature_selection import SelectPercentile
from sklearn.base import clone
OUT.mkdir(exist_ok=True,parents=True)
def daic():
 d=pd.read_pickle(ROOT/'data/daic_woz/features_cache.pkl')
 assert d.Participant_ID.is_unique
 tr,dev,te=[d.split==k for k in ['train','dev','test']]
 probs=[]
 for key in ['txt','aud','vis']:
  x=d.filter(regex='^'+key+'_').replace([np.inf,-np.inf],np.nan)
  best=(-1,None)
  for clf in [LogisticRegression(C=.05,class_weight='balanced',max_iter=3000),ExtraTreesClassifier(n_estimators=350,class_weight='balanced',random_state=42,n_jobs=2)]:
   m=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),clf).fit(x[tr],d.label[tr])
   score=f1_score(d.label[dev],m.predict(x[dev]),average='macro')
   if score>best[0]:best=score,m
  m=best[1]
  joblib.dump(m,OUT/('daic_'+key+'.joblib'))
  probs.append(m.predict_proba(x[te])[:,1])
  report('daic_'+key,d.label[te],m.predict(x[te]))
 report('daic_average',d.label[te],np.mean(probs,axis=0)>=.5)
def words():
 d=pd.read_csv(ROOT/'data/benchmark/emotion_benchmark.csv')
 groups=[''.join(c for c in s.lower() if c.isalnum()) for s in d.text]
 m=make_pipeline(FeatureUnion([('words',TfidfVectorizer(ngram_range=(1,2))),('chars',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True))]),SVC(kernel='linear',C=2,class_weight='balanced'))
 cv=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(d.text,d.emotion,groups))
 report('text_words_chars',d.emotion,cross_val_predict(m,d.text,d.emotion,cv=cv))
 joblib.dump(m.fit(d.text,d.emotion),OUT/'words.joblib')
def speech():
 import soundfile as sf
 rows=[]
 for kind in ['Speech','Song']:
  with zipfile.ZipFile(Path.home()/'Downloads'/f'Audio_{kind}_Actors_01-24.zip') as z:
   for name in z.namelist():
    if not name.lower().endswith('.wav'):continue
    parts=Path(name).stem.split('-')
    actor=int(parts[-1])
    if kind=='Song' and actor>=21:continue
    rows.append((features(*sf.read(io.BytesIO(z.read(name)),dtype='float32')),'neutral calm joy sadness anger fear disgust surprise'.split()[int(parts[2])-1],actor))
 x,y,a=map(np.asarray,zip(*rows))
 test=a>=21
 print('voice train/test',sum(~test),sum(test))
 m=ExtraTreesClassifier(n_estimators=350,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=2).fit(x[~test],y[~test])
 report('speech_song8',y[test],m.predict(x[test]))
 joblib.dump(m,OUT/'speech_song8.joblib',compress=3)
if __name__=='__main__':
 words()
 daic()
 speech()

