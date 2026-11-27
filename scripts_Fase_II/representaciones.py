"""Pipelines de tokens exactos a matrices; importar desde scripts para cargar joblib."""
import json
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline

def decodificar_tokens(values):
    return [json.loads(v) for v in values]

def identidad(tokens):
    return tokens

def crear_pipeline(representacion, ngram_range, min_df, max_df):
    steps = [('tokens', FunctionTransformer(decodificar_tokens, validate=False)),
             ('conteos', CountVectorizer(analyzer='word', tokenizer=identidad,
                 preprocessor=None, token_pattern=None, lowercase=False,
                 stop_words=None, ngram_range=tuple(ngram_range), min_df=min_df,
                 max_df=max_df, binary=representacion == 'binaria'))]
    if representacion == 'tfidf':
        steps.append(('tfidf', TfidfTransformer(norm='l2', smooth_idf=True)))
    elif representacion not in ('binaria', 'frecuencia'):
        raise ValueError(representacion)
    return Pipeline(steps)
