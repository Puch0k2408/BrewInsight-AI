"""Import BeerAdvocate key-value records, clean CSV, and create a labeled synthetic demo."""
from pathlib import Path
import gzip
import hashlib
import re
import numpy as np
import pandas as pd

FIELDS = {'beer/beerId':'product_id','beer/name':'product','beer/brewerId':'brewery_id',
          'beer/style':'style','review/text':'text','review/overall':'overall',
          'review/taste':'taste','review/aroma':'aroma','review/appearance':'appearance',
          'review/palate':'palate','review/time':'date'}
COLS = list(FIELDS.values())
ASPECTS = ('taste','aroma','appearance','mouthfeel','price','packaging','other')
LABELS = ('negative','neutral','positive')

def read_source(path, limit=None):
    path = Path(path)
    if path.suffix.lower() == '.csv':
        df = pd.read_csv(path, nrows=limit, dtype={'product_id':str,'brewery_id':str,'ProductId':str})
        if {'ProductId','Text','Score','Time'} <= set(df):
            df = df.rename(columns={'ProductId':'product_id','Text':'text','Score':'overall','Time':'date'})
            df['product'] = df['product_id']
            df['brewery_id'] = 'unknown'
            df['style'] = 'Food (category unspecified)'
            df['date'] = pd.to_datetime(pd.to_numeric(df.date,errors='coerce'),unit='s',utc=True,errors='coerce')
            df = df[list(set(df.columns) & set(COLS))]
        return df
    opener = gzip.open if path.suffix == '.gz' else open
    rows, record = [], {}
    with opener(path, 'rt', encoding='utf-8', errors='replace') as f:
        for line in f:
            if not line.strip():
                if 'text' in record:
                    rows.append(record)
                    if limit and len(rows) >= limit: break
                record = {}
                continue
            key, sep, val = line.strip().partition(': ')
            if sep and key in FIELDS: record[FIELDS[key]] = val
        else:
            if 'text' in record and (not limit or len(rows)<limit): rows.append(record)
    df = pd.DataFrame(rows)
    if 'date' in df: df['date'] = pd.to_datetime(pd.to_numeric(df.date, errors='coerce'), unit='s', utc=True, errors='coerce')
    return df

def clean(raw):
    required = {'product_id','product','brewery_id','style','text','overall','date'}
    if missing := required - set(raw.columns): raise ValueError(f'Missing columns: {sorted(missing)}')
    d = raw.copy()
    for c in ('product_id','brewery_id','product','style','text'):
        d[c] = d[c].astype('string').str.strip().str.replace(r'\s+', ' ', regex=True).replace('',pd.NA)
    for c in ('overall','taste','aroma','appearance','palate'):
        if c not in d: d[c] = np.nan
        # Original BeerAdvocate scores can be written as 4.5/5.
        s = d[c].astype('string').str.strip().str.replace(r'/5(?:\.0)?$', '', regex=True)
        d[c] = pd.to_numeric(s, errors='coerce').astype(float)
        d.loc[~d[c].between(0,5),c] = np.nan
    d['date'] = pd.to_datetime(d.date, errors='coerce', utc=True, format='mixed')
    d = d.dropna(subset=['product_id','brewery_id','product','style','text','overall','date'])
    d = d[d.text.str.len()>=12].copy()
    invalid = len(raw)-len(d)
    # Deduplicate identical normalized text globally before splitting.
    d['text_key'] = d.text.str.casefold().map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    before = len(d)
    d = d.drop_duplicates('text_key').copy()
    dup = before-len(d)
    d['label'] = np.select([d.overall<=2.5,d.overall<=3.5],['negative','neutral'],default='positive')
    d['review_id'] = d.text_key.str[:32]
    d['date'] = d.date.dt.strftime('%Y-%m-%d')
    return d.reset_index(drop=True), {'raw_rows':len(raw),'invalid_rows':invalid,'duplicate_rows':dup,'clean_rows':len(d)}

def demo(n=1200, seed=42):
    """Artificial data for smoke tests only; explicit rating and phrase generation."""
    rng=np.random.default_rng(seed)
    phrases={
      'taste':[['harsh bitter finish','unpleasant sour flavor','watery taste'],['ordinary flavor','mild taste','average bitterness'],['balanced refreshing taste','rich malty flavor','pleasant crisp finish']],
      'aroma':[['stale smell','unpleasant aroma','weak unpleasant scent'],['subtle aroma','ordinary smell','light scent'],['fresh floral aroma','pleasant citrus scent','rich roasted smell']],
      'appearance':[['cloudy unattractive color','flat foam','unappealing appearance'],['ordinary amber color','average foam','standard appearance'],['clear golden color','beautiful foam','attractive appearance']],
      'mouthfeel':[['thin watery body','rough texture','excessive carbonation'],['medium body','standard carbonation','ordinary texture'],['smooth mouthfeel','creamy body','pleasant carbonation']],
      'price':[['overpriced','poor value','too expensive'],['average price','usual cost','fairly ordinary value'],['excellent value','reasonable price','worth the cost']],
      'packaging':[['damaged packaging','leaking bottle','broken seal'],['ordinary label','standard bottle','simple packaging'],['attractive label','secure packaging','good bottle design']]}
    settings=['At dinner','During a tasting','On a weekend','With friends','At home','After a meal','At a cafe','At a festival']
    endings=['I would consider it again','My opinion may change','This was my first impression','I tried a fresh sample','I noted my impression','Compared with other products','That was my experience','I made tasting notes']
    rows=[]
    for i in range(n):
        p=i%24; sentiment=int(rng.choice(3,p=[.28,.30,.42])); a,b=rng.choice(list(phrases),2,replace=False)
        rating=float(rng.choice([[1,1.5,2,2.5],[3,3.5],[4,4.5,5]][sentiment]))
        actual=sentiment if rng.random()>.13 else int(rng.integers(3))
        x=rng.choice(phrases[a][actual]); y=rng.choice(phrases[b][actual if rng.random()>.2 else int(rng.integers(3))])
        text=f'{rng.choice(settings)}: {x}; {y}. {rng.choice(endings)}.'
        rows.append(dict(product_id=str(p),product=f'Demo beer {p:02}',brewery_id=str(p//4),style=['Lager','IPA','Stout'][p%3],text=text,overall=rating,date=(pd.Timestamp('2024-01-01')+pd.Timedelta(int(rng.integers(500)), unit="D")).date().isoformat(),taste=np.clip(rating+rng.normal(0,.5),0,5),aroma=np.clip(rating+rng.normal(0,.7),0,5),appearance=np.clip(rating+rng.normal(0,.9),0,5),palate=np.clip(rating+rng.normal(0,.6),0,5),source='synthetic'))
    rows.extend([rows[0].copy(),dict(rows[1], text=None),dict(rows[2],overall=99)])
    return pd.DataFrame(rows)
