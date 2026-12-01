import json
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys
import pytest
from brewinsight.llm import Client

class RateLimitError(Exception):
    status_code=429
    def __init__(self, delay):
        self.response=SimpleNamespace(headers={'retry-after':str(delay)})



def groq_client(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY','fake-test-key')
    monkeypatch.setenv('GROQ_MODEL','openai/gpt-oss-20b')
    factory=Mock()
    monkeypatch.setitem(sys.modules,'openai',SimpleNamespace(OpenAI=factory,RateLimitError=RateLimitError))
    client=Client('groq')
    assert factory.call_args.kwargs['base_url']=='https://api.groq.com/openai/v1'
    assert factory.call_args.kwargs['max_retries']==0
    return client


def answer(content=None):
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop',message=SimpleNamespace(content=content or json.dumps({'sentiment':'negative','complaints':['taste']})))],usage=SimpleNamespace(prompt_tokens=100,completion_tokens=25))


def rate_error(delay):
    return RateLimitError(delay)


def test_groq_structured_output(monkeypatch):
    client=groq_client(monkeypatch); create=client.client.chat.completions.create
    create.return_value=answer()
    result=client.classify('Bad taste')
    kwargs=create.call_args.kwargs
    assert kwargs['model']=='openai/gpt-oss-20b'
    assert kwargs['response_format']['json_schema']['strict'] is True
    assert kwargs['reasoning_effort']=='low'
    assert result['sentiment']=='negative' and result['input_tokens']==100


def test_groq_retries_429(monkeypatch):
    client=groq_client(monkeypatch); create=client.client.chat.completions.create
    create.side_effect=[rate_error(7),answer()]
    with patch('brewinsight.llm.time.sleep') as sleep:
        assert client.classify('Bad taste')['complaints']==['taste']
        sleep.assert_called_once_with(7)
    assert create.call_count==2


def test_groq_does_not_retry_long_quota(monkeypatch):
    client=groq_client(monkeypatch); create=client.client.chat.completions.create
    create.side_effect=rate_error(3600)
    with patch('brewinsight.llm.time.sleep') as sleep, pytest.raises(RateLimitError):
        client.classify('Bad taste')
    sleep.assert_not_called()
    assert create.call_count==1


def test_groq_validates_output(monkeypatch):
    client=groq_client(monkeypatch)
    client.client.chat.completions.create.return_value=answer('{}')
    with pytest.raises(ValueError): client.classify('Bad taste')
