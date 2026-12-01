# Groq — OpenAI GPT-OSS 20B

Groq is an external API, not the OpenAI hosted API. Use only a free-plan account if the budget is zero; verify account limits. Never commit `.env` or send confidential reviews or personal data. Only review text is sent, not review IDs, star scores or class labels. Inspect and anonymize text where needed before sending it.

In `.env` (not `.env.example`): `GROQ_API_KEY=...` and `GROQ_MODEL=openai/gpt-oss-20b`.

```powershell
python -m pytest -q
python -c "from dotenv import load_dotenv; load_dotenv(); from brewinsight.llm import Client; print(Client('groq').classify('Awful taste and damaged packaging. Too expensive.'))"
python -m brewinsight.benchmark --provider groq --limit 30 --confirm-api-cost
```

The confirmation flag acknowledges that external calls can incur charges, not that billing is enabled. Run the larger benchmark only after checking free quota, the 30-review smoke test and privacy. Save the small result first:

```powershell
Copy-Item artifacts/llm_groq.json artifacts/llm_groq_30.json
Copy-Item artifacts/llm_groq.csv artifacts/llm_groq_30.csv
python -m brewinsight.benchmark --provider groq --limit 300 --confirm-api-cost
```

Default rate pacing: six seconds between request starts; 429 retry follows short retry-after values, stops after bounded retries or a long wait. Authentication/authorization/quota failures stop additional requests; remaining items count as not attempted, not successes. Median latency excludes deliberate pacing between reviews but includes any retry delay inside a request. No API cost is inferred for cloud requests. Outputs are separate from Ollama results. The same 300-review hash should match earlier experiments. Structured output is schema-validated; quality of complaint extraction still needs manual gold labels. GPT-OSS uses low reasoning effort and 512 completion token cap, so settings differ from local models; record this in experiment notes.

Sources: https://console.groq.com/docs/structured-outputs ; https://console.groq.com/docs/rate-limits ; https://console.groq.com/docs/api-reference
