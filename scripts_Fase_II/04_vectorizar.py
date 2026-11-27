"""Ajustar 36 pipelines solo con train y auditar ausencia de filtración."""
from pathlib import Path
import csv
import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
import importlib.metadata
import joblib
import numpy as np
from scipy import sparse
from representaciones import crear_pipeline

ROOT = Path(__file__).resolve().parents[1]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))
def write_tsv(p, rows):
    with p.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        w.writeheader(); w.writerows(rows)

def main():
    original = ROOT / 'datos/procesados/documents.tsv'
    split_report = json.loads((ROOT / 'documentacion/reporte_particiones.json').read_text(encoding='utf-8'))
    prep = json.loads((ROOT / 'config/preprocesamiento.json').read_text(encoding='utf-8'))
    assert sha(original) == split_report['sha256_documents'] == prep['sha256_documents']
    docs = read(original)
    out = ROOT / 'datos/procesados/representaciones'
    models = ROOT / 'modelos/representaciones'
    out.mkdir(parents=True, exist_ok=True); models.mkdir(parents=True, exist_ok=True)
    summaries, configs = [], []
    for norm in ('N0', 'N1', 'N2'):
        p = ROOT / f'datos/procesados/preprocesamiento/{norm}.tsv'
        assert sha(p) == prep['resultados'][norm]['sha256']
        rows = read(p)
        assert [(r['fragment_id'], r['split']) for r in rows] == [(r['fragment_id'], r['split']) for r in docs]
        parts = {s: [r for r in rows if r['split'] == s] for s in ('train', 'dev', 'test')}
        train = [r['tokens_json'] for r in parts['train']]
        for grams in ((1, 1), (1, 2)):
            for threshold, min_df, max_df in [('amplio', 1, 1.0), ('filtrado', 2, .95)]:
                for rep in ('binaria', 'frecuencia', 'tfidf'):
                    exp = f'{norm}_{grams[0]}-{grams[1]}_{threshold}_{rep}'
                    pipeline = crear_pipeline(rep, grams, min_df, max_df)
                    xtrain = pipeline.fit_transform(train).tocsr()
                    vectorizer = pipeline.named_steps['conteos']
                    names = vectorizer.get_feature_names_out()
                    frozen_vocab = dict(vectorizer.vocabulary_)
                    frozen_idf = pipeline.named_steps['tfidf'].idf_.copy() if rep == 'tfidf' else None
                    # Oráculo independiente: documentos de entrenamiento que contienen cada n-grama.
                    df = Counter()
                    for value in train:
                        tokens = json.loads(value)
                        features = {' '.join(tokens[i:i+n]) for n in range(grams[0], grams[1]+1) for i in range(len(tokens)-n+1)}
                        df.update(features)
                    expected = {term for term, n in df.items() if n >= min_df and n <= max_df * len(train)}
                    assert set(names) == expected
                    if frozen_idf is not None:
                        assert np.allclose(frozen_idf, [np.log((1+len(train))/(1+df[t]))+1 for t in names])
                    directory = out / exp
                    directory.mkdir(exist_ok=True)
                    for split, records in parts.items():
                        matrix = xtrain if split == 'train' else pipeline.transform([r['tokens_json'] for r in records]).tocsr()
                        assert matrix.shape == (len(records), len(names))
                        assert np.isfinite(matrix.data).all() and (matrix.data >= 0).all()
                        if rep == 'binaria':
                            assert (matrix.data == 1).all()
                        if rep == 'frecuencia':
                            assert np.equal(matrix.data, np.floor(matrix.data)).all()
                        zero = np.diff(matrix.indptr) == 0
                        sparse.save_npz(directory / f'{split}.npz', matrix)
                        write_tsv(directory / f'{split}_ids.tsv', [{'row_index': i, 'fragment_id': r['fragment_id'], 'split': split, 'is_zero': int(zero[i])} for i, r in enumerate(records)])
                        summaries.append({'experiment_id': exp, 'normalizacion': norm, 'representacion': rep, 'ngram_range': str(grams), 'min_df': min_df, 'max_df': max_df, 'split': split, 'documentos': matrix.shape[0], 'dimensiones': matrix.shape[1], 'nnz': matrix.nnz, 'vectores_cero': int(zero.sum())})
                    assert frozen_vocab == vectorizer.vocabulary_
                    if frozen_idf is not None:
                        assert np.array_equal(frozen_idf, pipeline.named_steps['tfidf'].idf_)
                    joblib.dump(pipeline, models / f'{exp}.joblib')
                    reloaded = joblib.load(models / f'{exp}.joblib')
                    assert (reloaded.transform(train[:2]) != xtrain[:2]).nnz == 0
                    write_tsv(directory / 'features.tsv', [{'feature_index': i, 'term': term} for i, term in enumerate(names)])
                    configs.append({'experiment_id': exp, 'normalizacion': norm, 'representacion': rep, 'ngram_range': list(grams), 'min_df': min_df, 'max_df': max_df, 'uso': ['clustering'] + (['LDA'] if rep == 'frecuencia' else ['NMF'] if rep == 'tfidf' else []), 'pipeline': f'modelos/representaciones/{exp}.joblib', 'sha256_pipeline': sha(models / f'{exp}.joblib')})
    summary = ROOT / 'resultados/experimentos/representaciones.tsv'
    write_tsv(summary, summaries)
    files = [p for p in out.rglob('*') if p.is_file()] + list(models.glob('*.joblib'))
    manifest = {'version': 'representaciones_v1', 'ajuste': 'solo train, 210 fragmentos', 'entrada': 'tokens_json derivados exclusivamente de text', 'SVD': False, 'configuraciones': configs, 'sha256_documents': sha(original), 'sha256_script': sha(Path(__file__)), 'sha256_modulo': sha(ROOT / 'scripts/representaciones.py'), 'archivos': {p.relative_to(ROOT).as_posix(): sha(p) for p in files}, 'validaciones': {'vocabularios_contrastados_con_df_train': True, 'idf_contrastado_con_formula_train': True, 'transform_no_modifica_vocabulario_ni_idf': True, 'carga_joblib_verificada': True, 'matrices_finitas_no_negativas': True, 'tokens_sin_filtrado_implicito': True}}
    (ROOT / 'config/representaciones.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    versions = {name: importlib.metadata.version(name) for name in ('scikit-learn','numpy','scipy','joblib','threadpoolctl','narwhals','cloudpickle')}
    (ROOT / 'requirements.txt').write_text(''.join(f'{k}=={v}\n' for k,v in versions.items()), encoding='utf-8')
    versions.update(python=platform.python_version(), executable=sys.executable, scope='Entorno independiente de vectorización/modelado. Para regenerar paso 3 se requiere además spaCy 3.8.16 y es_core_news_sm 3.8.0.')
    (ROOT / 'documentacion/entorno_vectorizacion.json').write_text(json.dumps(versions, indent=2)+'\n', encoding='utf-8')
    inherited = json.loads((ROOT / 'documentacion/manifiesto_base.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT / e['destino']) == e['sha256'] for e in inherited['archivos'])
    print(json.dumps({'pipelines': len(configs), 'matrices': len(summaries), 'rango_dimensiones': [min(r['dimensiones'] for r in summaries), max(r['dimensiones'] for r in summaries)], 'vectores_cero_total': sum(r['vectores_cero'] for r in summaries), 'validaciones': manifest['validaciones']}, indent=2))

if __name__ == '__main__':
    main()
