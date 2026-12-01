import gzip,json
import pandas as pd
import pytest
from brewinsight.data import demo,clean,read_source
from brewinsight.model import train_eval,split_data
from brewinsight.db import engine,load,query
from brewinsight.llm import validate
from brewinsight.stats import analyze

def test_clean():
    d,q=clean(demo()); assert q['invalid_rows']==2 and q['duplicate_rows']>=1; assert d.text_key.is_unique; assert d.overall.between(0,5).all(); assert set(d.label)=={'negative','neutral','positive'}; assert q['raw_rows']==q['invalid_rows']+q['duplicate_rows']+q['clean_rows']

def test_import_gzip(tmp_path):
    p=tmp_path/'reviews.txt.gz'
    with gzip.open(p,'wt') as f: f.write('beer/beerId: 1\nbeer/brewerId: 2\nbeer/name: Sample\nbeer/style: IPA\nreview/text: A very fresh taste.\nreview/overall: 4.5/5\nreview/time: 1234567890\n')
    d,_=clean(read_source(p)); assert len(d)==1 and d.iloc[0].label=='positive'

def test_holdout():
    d,_=clean(demo()); a,b=split_data(d); assert not set(a.product_id)&set(b.product_id); assert not set(a.text_key)&set(b.text_key)

def test_model():
    d,_=clean(demo()); _,test,m=train_eval(d); assert 0<=m['tfidf_logreg']['macro_f1']<=1; assert len(test)==m['test_rows']; assert sum(map(sum,m['tfidf_logreg']['confusion_matrix']))==len(test)

def test_sql():
    d,_=clean(demo()); db=engine('sqlite://'); load(d,db); ranking=query(db,'product_ranking'); trends=query(db,'monthly_trends'); assert len(ranking)==24; assert ranking.negative_share.between(0,1).all(); assert trends.groupby('style').head(1).previous_observed_share.isna().all(); load(d,db); assert query(db,'product_ranking').reviews.sum()==len(d)

def test_stats():
    d,_=clean(demo()); s=analyze(d); assert s['n_products']==24 and 0<=s['p_value']<=1

@pytest.mark.parametrize('bad',['{}','not json','{"sentiment":"great","complaints":[]}','{"sentiment":"positive","complaints":["invented"]}'])
def test_invalid_llm(bad):
    with pytest.raises(ValueError): validate(bad)

def test_valid_llm():
    assert validate('{"sentiment":"negative","complaints":["taste","taste"]}')['complaints']==['taste']

def test_food_csv(tmp_path):
    p=tmp_path/'Reviews.csv'; pd.DataFrame({'ProductId':['A'],'Text':['A pleasant fresh taste.'],'Score':[4],'Time':[1234567890]}).to_csv(p,index=False)
    d,_=clean(read_source(p)); assert d.iloc[0].product_id=='A' and d.iloc[0].brewery_id=='unknown' and d.iloc[0].label=='positive'
