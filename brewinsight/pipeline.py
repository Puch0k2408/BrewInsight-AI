import argparse,json
from pathlib import Path
import joblib
from dotenv import load_dotenv
from .data import read_source,clean,demo
from .model import train_eval
from .stats import analyze
from .db import engine,load,query


def run(raw,source,output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    df,quality=clean(raw); model,test,metrics=train_eval(df)
    metrics.update(source=source,quality=quality,statistics=analyze(df),label_definition='overall <=2.5 negative, <=3.5 neutral, otherwise positive; proxy labels')
    # Train/evaluate first, then publish the cleaned data and reports.
    db=engine(); load(df,db)
    for old in output.glob('llm_*'):
        if old.suffix in ('.csv','.json'): old.unlink()  # Avoid stale benchmark results after changing input.
    df.to_csv(output/'clean.csv',index=False); test.to_csv(output/'test.csv',index=False)
    joblib.dump(model,output/'model.joblib')
    for name in ('product_ranking','monthly_trends'): query(db,name).to_csv(output/f'{name}.csv',index=False)
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8')
    return metrics


def main():
    load_dotenv(); p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--demo',action='store_true'); g.add_argument('--input',type=Path); p.add_argument('--limit',type=int,default=10000); p.add_argument('--output',default='artifacts'); a=p.parse_args()
    if a.limit<1: p.error('--limit must be positive')
    m=run(demo() if a.demo else read_source(a.input,a.limit),'synthetic demo' if a.demo else f'user-supplied historical source: {a.input.name}',a.output)
    print(json.dumps({k:m[k] for k in ('source','quality','train_rows','test_rows','statistics')},indent=2)); print('Macro-F1:',m['tfidf_logreg']['macro_f1'])
if __name__=='__main__': main()
