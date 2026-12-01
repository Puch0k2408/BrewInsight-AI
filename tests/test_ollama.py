import io
import json
from unittest.mock import Mock
import pandas as pd
import pytest
from brewinsight.llm import Client
from brewinsight.benchmark import benchmark_sample


def test_ollama_request_and_response(monkeypatch):
    monkeypatch.delenv('OLLAMA_MODEL', raising=False)
    monkeypatch.delenv('OLLAMA_NUM_CTX', raising=False)
    client=Client('ollama')
    client.opener=Mock()
    client.opener.open.return_value=io.BytesIO(json.dumps({
        'done':True,'done_reason':'stop','message':{'content':json.dumps({'sentiment':'negative','complaints':['taste','price']})},
        'prompt_eval_count':100,'eval_count':12,'prompt_eval_duration':1000000,'eval_duration':2000000
    }).encode())
    result=client.classify('Awful taste, too expensive.')
    request=client.opener.open.call_args.args[0]
    body=json.loads(request.data)
    assert request.full_url=='http://127.0.0.1:11434/api/chat'
    assert body['model']=='qwen2.5:7b' and body['stream'] is False
    assert body['format']['required']==['sentiment','complaints']
    assert result['sentiment']=='negative' and result['complaints']==['taste','price']
    assert result['input_tokens']==100 and result['generation_ms']==2


def test_ollama_rejects_bad_json():
    client=Client('ollama'); client.opener=Mock()
    client.opener.open.return_value=io.BytesIO(b'{"done":true,"message":{"content":"{}"}}')
    with pytest.raises(ValueError): client.classify('test')


def test_benchmark_sample():
    d=pd.DataFrame({'label':['negative']*20+['neutral']*20+['positive']*100})
    a=benchmark_sample(d,30); b=benchmark_sample(d,30)
    assert a.index.equals(b.index) and a.label.value_counts().to_dict()=={'negative':10,'neutral':10,'positive':10}
    assert a.index.is_unique
