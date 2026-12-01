# Local Qwen via Ollama (Windows 11)

This update uses the local native Ollama API at 127.0.0.1:11434/api/chat. No API key, new Python package, or retraining is required. The default model is qwen2.5:7b, with 4096 context tokens. Optional .env settings: OLLAMA_MODEL=qwen2.5:7b and OLLAMA_NUM_CTX=4096. Keep the existing .env private. Keep ollama serve running in a separate terminal.

Run from the project root in the active virtual environment:

```powershell
python -m pytest -q
python -c "from brewinsight.llm import Client; print(Client('ollama').classify('Awful taste and damaged packaging. Too expensive.'))"
python -m brewinsight.benchmark --provider ollama --limit 30
python -m streamlit run app.py
```

The benchmark uses a fixed approximately class-balanced holdout sample (seed 42) across providers. 30 rows means 10 per class if available. Compare `ml_all.macro_f1` and `llm_all_including_failures.macro_f1`, not full-holdout metrics. Report coverage and latency. Failure predictions count against recall/F1; the 3-class confusion matrix excludes failed predictions, so use coverage as well. Ground truth comes from rating-derived labels, not manual sentiment annotation. Complaint extraction is not independently scored without manual aspect labels. Local API fee is zero; electricity and hardware costs are not measured. The sample is a pilot, not representative of actual class prevalence. Rerunning the same provider replaces its previous benchmark files.

Output: artifacts/llm_ollama.json and artifacts/llm_ollama.csv. Existing model, dataset, database and .env remain unchanged by the update. Tests use mock API responses; live GPU/HTTP behavior must be checked on the actual laptop.

API documentation: https://docs.ollama.com/api/chat and https://docs.ollama.com/capabilities/structured-outputs
