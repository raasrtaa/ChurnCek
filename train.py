import pandas as pd, json, numpy as np
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score as a, precision_score as p, recall_score as r, f1_score as f, confusion_matrix
d=pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
d['TotalCharges']=pd.to_numeric(d.TotalCharges,errors='coerce').fillna(0)
d=d.drop(columns='customerID'); y=(d.pop('Churn')=='Yes').astype(int)
d['gender']=(d.gender=='Male').astype(int)
for c in ['Partner','Dependents','PhoneService','PaperlessBilling']: d[c]=(d[c]=='Yes').astype(int)
X=pd.get_dummies(d,columns=list(d.select_dtypes(exclude='number').columns),dtype=int)
A,B,ya,yb=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
g=GridSearchCV(RF(n_estimators=80,class_weight='balanced',random_state=42),{'max_depth':[5,6,7,8],'min_samples_leaf':[5,15,30]},scoring='f1',cv=5,n_jobs=-1).fit(A,ya)
# True = pakai Random Forest yang sama persis dengan notebook
PAKAI_MODEL_NOTEBOOK = False
m=RF(n_estimators=100,random_state=42).fit(A,ya) if PAKAI_MODEL_NOTEBOOK else g.best_estimator_
ket=f'Random Forest, {m.n_estimators} pohon, max_depth {m.max_depth}, min_samples_leaf {m.min_samples_leaf}, class_weight {m.class_weight}'; pr=m.predict_proba(B)[:,1]; h=(pr>=.5).astype(int)
met=[a(yb,h),p(yb,h),r(yb,h),f(yb,h)]; print(g.best_params_,g.best_score_,met,confusion_matrix(yb,h).ravel(),X.shape)
def node(t,i):
    if t.children_left[i]<0:
        v=t.value[i][0]; return round(float(v[1]/v.sum()),3)
    return [int(t.feature[i]),round(float(t.threshold[i]),3),node(t,t.children_left[i]),node(t,t.children_right[i])]
raw=pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv'); raw['TotalCharges']=pd.to_numeric(raw.TotalCharges,errors='coerce'); raw['c']=(raw.Churn=='Yes').astype(int)
rate=lambda col:{str(k):round(float(v)*100,1) for k,v in raw.groupby(col).c.mean().items()}
raw['tg']=pd.cut(raw.tenure,[-1,12,24,48,72],labels=['0-12 bln','13-24 bln','25-48 bln','49-72 bln'])
ins={'n':len(raw),'churn':round(raw.c.mean()*100,1),'tenure':round(raw.tenure.mean(),1),'bill':round(raw.MonthlyCharges.mean(),2),'contract':rate('Contract'),'internet':rate('InternetService'),'tg':rate('tg')}
json.dump({'f':list(X.columns),'t':[node(e.tree_,0) for e in m.estimators_],'m':met,'d':ket,'i':ins},open('model.json','w'),separators=(',',':'))
# Masukkan model ke template untuk membuat index.html
html = open('template.html', encoding='utf-8').read()
open('index.html', 'w', encoding='utf-8').write(html.replace('__M__', open('model.json').read()))
print('Selesai: index.html diperbarui')
