"""Read-only validation of saved benchmark results; never sends API requests."""
import hashlib
import json
from pathlib import Path

import pandas as pd
from .benchmark import benchmark_sample


def load_comparisons(root, source):
    root = Path(root)
    files = sorted(root.glob('llm_*.json'))
    if not files:
        return {}, []
    try:
        test = pd.read_csv(root / 'test.csv', dtype={'review_id': str})
    except (OSError, ValueError) as exc:
        return {}, [f'Нет корректной тестовой выборки: {type(exc).__name__}']
    groups, warnings, hashes = {}, [], {}
    for path in files:
        try:
            record = json.loads(path.read_text(encoding='utf-8'))
            n = int(record['requested'])
            if record['source'] != source or not 3 <= n <= len(test):
                raise ValueError('источник или размер выборки не совпадает')
            if n not in hashes:
                sample = benchmark_sample(test, n)
                hashes[n] = hashlib.sha256(json.dumps(sample.review_id.tolist()).encode()).hexdigest()
            if record['sample_id_sha256'] != hashes[n]:
                raise ValueError('хеш выборки не совпадает с текущим test.csv')
            for k in ('ml_all', 'llm_all_including_failures'):
                metric = record[k]
                if not 0 <= metric['macro_f1'] <= 1 or len(metric['label_order']) != 3:
                    raise ValueError('некорректные метрики')
                _ = metric['report']['accuracy'], metric['report']['negative']['recall'], metric['confusion_matrix']
            if not 0 <= record['coverage'] <= 1 or not 0 <= record['success'] <= n:
                raise ValueError('некорректное покрытие')
            key = (n, hashes[n])
            group = groups.setdefault(key, {})
            if group and next(iter(group.values()))['ml_all'] != record['ml_all']:
                raise ValueError('различаются результаты базовой модели')
            name = record['model'] + ' · ' + record['provider']
            # Prefer named archived reports over the rolling provider alias.
            if name not in group or path.stem != 'llm_' + record['provider']:
                group[name] = record
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            warnings.append(f'{path.name}: {exc}')
    return groups, warnings


def comparison_rows(group):
    base = next(iter(group.values()))['ml_all']
    def row(name, metric, latency=None, coverage=None):
        report = metric['report']
        return {'Модель':name, 'Macro-F1':metric['macro_f1'], 'Accuracy':report['accuracy'],
                'Recall негативных':report['negative']['recall'], 'Recall нейтральных':report['neutral']['recall'],
                'Precision негативных':report['negative']['precision'], 'Задержка, мс':latency, 'Coverage':coverage}
    rows = [row('TF-IDF + Logistic Regression', base)]
    rows += [row(name, record['llm_all_including_failures'],record.get('median_latency_ms'),record['coverage']) for name,record in group.items()]
    return pd.DataFrame(rows).sort_values('Macro-F1',ascending=False)
