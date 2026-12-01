import hashlib
import json
import sys
import pandas as pd
import pytest
from brewinsight.benchmark import benchmark_sample, main
from brewinsight.model import metrics
from brewinsight.reporting import load_comparisons, comparison_rows


def test_benchmark_cli_registered_before_parse(monkeypatch, capsys):
    monkeypatch.setattr(sys,'argv',['benchmark','--help'])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code==0
    assert '--request-interval' in capsys.readouterr().out
    monkeypatch.setattr(sys,'argv',['benchmark','--provider','groq','--confirm-api-cost','--request-interval','-1'])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code==2
    assert 'nonnegative' in capsys.readouterr().err


def test_comparison_same_sample(tmp_path):
    test=pd.DataFrame({'review_id':[str(i) for i in range(12)],'label':['negative','neutral','positive']*4})
    test.to_csv(tmp_path/'test.csv',index=False)
    sample=benchmark_sample(test,9)
    digest=hashlib.sha256(json.dumps(sample.review_id.tolist()).encode()).hexdigest()
    m=metrics(sample.label,sample.label)
    report={'source':'source','model':'a','provider':'ollama','requested':9,'success':9,'coverage':1,'sample_id_sha256':digest,'ml_all':m,'llm_all_including_failures':m}
    for filename, model, h in [('llm_a.json','a',digest),('llm_ollama.json','a',digest),('llm_b.json','b',digest),('llm_stale.json','c','bad')]:
        (tmp_path/filename).write_text(json.dumps(dict(report,model=model,sample_id_sha256=h)))
    groups, warnings=load_comparisons(tmp_path,'source')
    assert len(groups)==1 and len(warnings)==1
    assert len(comparison_rows(groups[(9,digest)]))==3
    assert load_comparisons(tmp_path,'wrong source')[0]=={}


def test_missing_benchmarks(tmp_path):
    assert load_comparisons(tmp_path,'source')==({},[])
