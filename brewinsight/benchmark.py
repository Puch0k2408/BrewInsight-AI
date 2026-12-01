"""Benchmark API models on the same held-out sample. Costs are opt-in and explicit."""
import argparse,json,sys,hashlib,time
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from .llm import Client, PROVIDERS
from .model import metrics
from .data import ASPECTS, LABELS
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score

def benchmark_sample(d, limit):
    """Fixed approximately class-balanced holdout; identical for all providers."""
    n=min(limit,len(d)); parts=[]
    for i,label in enumerate(LABELS):
        rows=d[d.label==label]; k=min(len(rows),n//len(LABELS)+(i<n%len(LABELS)))
        parts.append(rows.sample(k,random_state=42))
    sample=pd.concat(parts)
    if len(sample)<n:
        sample=pd.concat([sample,d.drop(index=sample.index).sample(n-len(sample),random_state=42)])
    return sample.sample(frac=1,random_state=42).copy()

def main():
    load_dotenv(); p=argparse.ArgumentParser(description=__doc__); p.add_argument('--provider',choices=PROVIDERS,required=True); p.add_argument('--limit',type=int,default=30); p.add_argument('--artifacts',type=Path,default=Path('artifacts')); p.add_argument('--confirm-api-cost',action='store_true'); p.add_argument('--input-usd-per-million',type=float); p.add_argument('--output-usd-per-million',type=float); p.add_argument('--aspect-gold',type=Path,help='CSV review_id,complaints (JSON array), manually labeled')
    p.add_argument('--request-interval',type=float,default=6.0,help='Minimum seconds between Groq request starts (default: 6)')
    a = p.parse_args()
    if a.request_interval<0: p.error('request interval must be nonnegative')
    if a.provider!='ollama' and not a.confirm_api_cost: p.error('API requests may incur charges; add --confirm-api-cost')
    if a.limit<3: p.error('limit must be at least 3')
    source=json.loads((a.artifacts/'metrics.json').read_text())['source']
    d=pd.read_csv(a.artifacts/'test.csv',dtype={'review_id':str}); sample=benchmark_sample(d,a.limit); client=Client(a.provider)
    out=[]; previous_start=None; stop_reason=None
    for i,row in enumerate(sample.itertuples(),1):
        if stop_reason:
            result={'error':'NotAttempted_'+stop_reason}
        else:
            if a.provider=='groq' and previous_start is not None:
                time.sleep(max(0,a.request_interval-(time.monotonic()-previous_start)))
            previous_start=time.monotonic()
            try: result=client.classify(row.text); result['complaints']=json.dumps(result['complaints']); result['error']=None
            except Exception as e:
                result={'error':type(e).__name__}
                if a.provider=='groq' and getattr(e,'status_code',None) in (401,403,429):
                    stop_reason=type(e).__name__
                    print('Stopping API requests: '+stop_reason+'; remaining reviews marked not attempted.',file=sys.stderr,flush=True)
        print(f'[{i}/{len(sample)}] '+('OK' if result['error'] is None else result['error']),file=sys.stderr,flush=True)
        out.append({'review_id':row.review_id,'gold':row.label,'ml_prediction':row.ml_prediction,**result})
    r=pd.DataFrame(out); good=r[r.error.isna()].copy(); report={'source':source,'model':client.model,'provider':a.provider,'requested':len(r),'success':len(good),'coverage':len(good)/len(r),'failure_types':r.error.value_counts().to_dict(),'sampling':'approximately class-balanced, seed 42, not population prevalence','sample_label_counts':r.gold.value_counts().to_dict(),'sample_id_sha256':hashlib.sha256(json.dumps(r.review_id.tolist()).encode()).hexdigest(),'ml_all':metrics(r.gold,r.ml_prediction),'llm_all_including_failures':metrics(r.gold,r.get('sentiment',pd.Series(index=r.index,dtype=object)).fillna('failed'))}
    if stop_reason: report['stop_reason']=stop_reason
    if a.provider=='ollama':
        report['api_fee_usd']=0.0  # Electricity and hardware costs excluded.
    if len(good):
        report.update(llm_success_only=metrics(good.gold,good.sentiment),ml_same_success_subset=metrics(good.gold,good.ml_prediction),median_latency_ms=float(good.latency_ms.median()))
        if 'prompt_eval_ms' in good:
            report['median_prompt_eval_ms']=float(good.prompt_eval_ms.median())
            report['median_generation_ms']=float(good.generation_ms.median())
        if good.input_tokens.notna().all() and good.output_tokens.notna().all():
            tokens=[int(good.input_tokens.sum()),int(good.output_tokens.sum())]; report['successful_request_tokens']=tokens
            if a.provider!='ollama' and a.input_usd_per_million is not None and a.output_usd_per_million is not None: report['estimated_usd_per_1000_successes']=(tokens[0]*a.input_usd_per_million+tokens[1]*a.output_usd_per_million)/1e6*1000/len(good)
        if a.aspect_gold:
            gold=pd.read_csv(a.aspect_gold,dtype={'review_id':str}); merged=good.merge(gold,on='review_id',suffixes=('_pred','_gold'),validate='one_to_one')
            if len(merged):
                enc=MultiLabelBinarizer(classes=ASPECTS); enc.fit([[]]); y=merged.complaints_gold.map(json.loads); pred=merged.complaints_pred.map(json.loads)
                if any(not isinstance(x,list) or set(x)-set(ASPECTS) for x in y): raise ValueError('Invalid gold complaints')
                report['aspect_micro_f1']=float(f1_score(enc.transform(y),enc.transform(pred),average='micro',zero_division=0)); report['aspect_gold_n']=len(merged)
    prefix=a.artifacts/f'llm_{a.provider}'; r.to_csv(prefix.with_suffix('.csv'),index=False); prefix.with_suffix('.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
