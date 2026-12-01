"""Descriptive statistics and a product-level association test; not causal."""
from scipy import stats
import numpy as np

def analyze(df):
    d=df.copy(); d['text_length']=d.text.str.len().astype(float)
    feature='taste' if d.taste.notna().any() else 'text_length'
    g=d.groupby('product_id')[[feature,'overall']].mean().dropna()
    result={'unit':'product means (one observation per product)','n_products':len(g),'hypothesis':f'Pearson correlation of mean {feature} and mean overall rating = 0','warning':'Exploratory; scores share a reviewer/rating process, selection bias and confounding remain. Not a causal effect.'}
    if len(g)>=3 and g[feature].nunique()>1 and g.overall.nunique()>1:
        r=stats.pearsonr(g[feature],g.overall); reg=stats.linregress(g[feature],g.overall); ci=r.confidence_interval()
        result.update(pearson_r=float(r.statistic),p_value=float(r.pvalue),r_ci_95=[float(ci.low),float(ci.high)],slope=float(reg.slope),intercept=float(reg.intercept),r_squared=float(reg.rvalue**2))
    return result
