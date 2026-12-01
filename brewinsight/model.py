"""Product-disjoint holdout; no ratings or product metadata used as model features."""
import time
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from .data import LABELS


def split_data(df):
    if df.product_id.nunique()<4: raise ValueError('Need at least four distinct products')
    splitter=GroupShuffleSplit(n_splits=20,test_size=.25,random_state=42)
    for a,b in splitter.split(df,groups=df.product_id):
        train,test=df.iloc[a].copy(),df.iloc[b].copy()
        if set(train.label)==set(test.label)==set(LABELS): return train,test
    raise ValueError('Could not construct a product-disjoint split with all labels; provide more data')


def metrics(y,p):
    return {'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),
            'report':classification_report(y,p,labels=LABELS,output_dict=True,zero_division=0),
            'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist(),'label_order':list(LABELS)}


def train_eval(df):
    train,test=split_data(df)
    model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=40000,sublinear_tf=True),LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42))
    model.fit(train.text,train.label)
    start=time.perf_counter(); pred=model.predict(test.text); duration=time.perf_counter()-start
    dummy=DummyClassifier(strategy='most_frequent').fit(np.zeros((len(train),1)),train.label)
    result={'train_rows':len(train),'test_rows':len(test),'train_products':train.product_id.nunique(),'test_products':test.product_id.nunique(),'split':'product-disjoint, seed 42','baseline':metrics(test.label,dummy.predict(np.zeros((len(test),1)))),'tfidf_logreg':metrics(test.label,pred),'batch_ms_per_review':duration*1000/len(test)}
    test['ml_prediction']=pred
    return model,test,result
