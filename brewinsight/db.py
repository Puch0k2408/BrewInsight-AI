from pathlib import Path
import os
import pandas as pd
from sqlalchemy import create_engine,text
SQL = Path(__file__).resolve().parents[1]/'sql'

def engine(url=None):
    return create_engine(url or os.getenv('DATABASE_URL','sqlite:///artifacts/brew.db'))

def load(df, db):
    # All operations in a single transaction. Intended for a dedicated demo DB.
    with db.begin() as conn:
        for statement in (SQL/'schema.sql').read_text().split(';'):
            if statement.strip(): conn.execute(text(statement))
        for table in ('reviews','products','breweries'): conn.execute(text(f'DELETE FROM {table}'))
        b=df[['brewery_id']].drop_duplicates().copy(); b['name']='Brewery '+b.brewery_id
        p=df[['product_id','brewery_id','product','style']].drop_duplicates('product_id').rename(columns={'product':'name'})
        r=df[['review_id','product_id','date','text','overall','taste','aroma','appearance','palate','label']]
        for name,frame in [('breweries',b),('products',p),('reviews',r)]:
            frame.to_sql(name,conn,if_exists='append',index=False,chunksize=1000)

def query(db, name):
    if name not in ('product_ranking','monthly_trends'): raise ValueError('Unknown report')
    with db.connect() as conn: return pd.read_sql_query(text((SQL/f'{name}.sql').read_text()),conn)
