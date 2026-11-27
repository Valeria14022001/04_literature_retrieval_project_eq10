"""Tres políticas fijas; no aprende vocabularios ni usa metadatos como entrada."""
import csv
import hashlib
import json
import platform
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import spacy

ROOT = Path(__file__).resolve().parents[1]
POS_EXCLUIR = {'DET', 'ADP', 'CCONJ', 'SCONJ', 'PRON'}
NEGACIONES = {'no', 'ni', 'nunca', 'jamás', 'sin', 'tampoco'}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def espacios(text):
    text = unicodedata.normalize('NFC', text)
    text = ''.join(' ' if unicodedata.category(c) in {'Cc', 'Cf', 'Zl', 'Zp'} else c for c in text)
    return re.sub(r'\s+', ' ', text).strip()

def preparar(text):
    return espacios(re.sub(r'[—–]|(?<!\w)-(?=[^\W\d_]|[¡¿«“])|(?<=[^\W\d_])-(?=\s|[¡¿.!?,;:»”]|$)', ' ', espacios(text)))

class Preprocesador:
    """API reutilizable en futuros Pipelines, sin estado aprendido del corpus."""
    def __init__(self, modelo='es_core_news_sm'):
        self.nlp = spacy.load(modelo, disable=['ner', 'parser'])
        if spacy.__version__ != '3.8.16' or self.nlp.meta['version'] != '3.8.0':
            raise ValueError('Versiones esperadas: spaCy 3.8.16 y modelo 3.8.0.')
        self.stopwords = set(self.nlp.Defaults.stop_words) - NEGACIONES

    def tokens(self, text, configuration):
        if configuration == 'N0':
            return [t.text for t in self.nlp.make_doc(text) if not t.is_space]
        if configuration not in ('N1', 'N2'):
            raise ValueError('Configuración desconocida')
        doc = self.nlp.make_doc(preparar(text)) if configuration == 'N1' else self.nlp(preparar(text))
        result = []
        for t in doc:
            if t.is_space or t.is_punct:
                continue
            if configuration == 'N1':
                value = t.text.lower()
                if value in self.stopwords:
                    continue
            else:
                if t.pos_ in POS_EXCLUIR or t.pos_ == 'SYM':
                    continue
                value = espacios(t.lemma_).lower()
            if value and any(c.isalnum() for c in value):
                result.append(value)
        return result

    def __call__(self, text, configuration='N0'):
        return ' '.join(self.tokens(text, configuration))

def main():
    source = ROOT / 'datos/procesados/documents.tsv'
    report_split = json.loads((ROOT / 'documentacion/reporte_particiones.json').read_text(encoding='utf-8'))
    if sha(source) != report_split['sha256_documents']:
        raise ValueError('Las particiones cambiaron.')
    with source.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    processor = Preprocesador()
    output = ROOT / 'datos/procesados/preprocesamiento'
    output.mkdir(parents=True, exist_ok=True)
    examples = []
    stats = {}
    for config in ('N0', 'N1', 'N2'):
        records = []
        counts = Counter()
        empty = []
        for row in rows:
            tokens = processor.tokens(row['text'], config)
            records.append({'fragment_id': row['fragment_id'], 'split': row['split'], 'text_processed': ' '.join(tokens), 'tokens_json': json.dumps(tokens, ensure_ascii=False), 'n_tokens': len(tokens), 'is_empty': int(not tokens)})
            counts[row['split']] += len(tokens)
            if not tokens:
                empty.append(row['fragment_id'])
        path = output / f'{config}.tsv'
        with path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), delimiter='\t', lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
        stats[config] = {'documentos': len(records), 'tokens_por_split': dict(counts), 'ids_vacios': empty, 'sha256': sha(path)}
    train = [r for r in rows if r['split'] == 'train'][:3]
    samples = [('sintetico_negaciones', 'No quiso partir, ni hablar; nunca regresó, jamás escribió y tampoco vivió sin recuerdos.'), ('sintetico_literario', '—¡Oh, caballero! Las doncellas soñaban con el crepúsculo y los recuerdos del alma.'), ('sintetico_vacio', '¡...!'), ('sintetico_stopwords', 'el la de y')]
    samples += [(r['fragment_id'], r['text'][:600]) for r in train]
    for identifier, text in samples:
        examples.append({'id': identifier, 'original': text, **{c: processor(text, c) for c in ('N0', 'N1', 'N2')}})
    # Casos semánticos relevantes: N1 conserva negaciones; N2 replica el filtro POS heredado.
    assert NEGACIONES.issubset(set(processor('no ni nunca jamás sin tampoco', 'N1').split()))
    assert processor('¡...!', 'N1') == processor('¡...!', 'N2') == ''
    assert processor('El Árbol.', 'N0') == 'El Árbol .'
    assert 'árbol' in processor('El Árbol.', 'N1').split()
    assert processor('el la de y', 'N1') == ''
    assert all(r['split'] in {'train', 'dev', 'test'} for r in rows)
    versions = {'python': platform.python_version(), 'spacy': spacy.__version__, 'modelo': 'es_core_news_sm', 'modelo_version': processor.nlp.meta['version'], 'pipes_activos': processor.nlp.pipe_names, 'sha256_script': sha(Path(__file__)), 'sha256_documents': sha(source), 'stopwords_N1': sorted(processor.stopwords), 'negaciones_protegidas_N1': sorted(NEGACIONES), 'POS_excluidos_N2': sorted(POS_EXCLUIR), 'resultados': stats, 'politica_vacios': 'Conservar fila/ID/split y marcar is_empty. No inventar tokens. En paso 4 registrar además vectores cero y definir exclusión consistente por comparación y split, ajustando solo con train. No cambiar particiones.'}
    (ROOT / 'config/preprocesamiento.json').write_text(json.dumps(versions, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (ROOT / 'documentacion/ejemplos_preprocesamiento.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    text = '''# Preprocesamiento — políticas v1

Tres tratamientos fijos del mismo campo text; las salidas se relacionan por fragment_id y split. No se procesan títulos ni autores como características. No se entrenaron vectorizadores ni modelos; spaCy es un recurso lingüístico preentrenado fijo. Se aplicaron políticas idénticas a todos los splits. Los ejemplos de inspección usan solo train y frases sintéticas; no se usaron resultados de test para decidir políticas.

| Política | Transformaciones |
|---|---|
| N0 | Solo tokenizador de spaCy; se conservan mayúsculas, puntuación, acentos y formas flexionadas. Se omiten tokens de espacio y se serializan con espacios. |
| N1 | Unicode NFC, regularización de espacios/controles, separación de rayas de diálogo; tokenización, minúsculas, retirada de puntuación/símbolos sin caracteres alfanuméricos y stopwords españolas. Se protegen no, ni, nunca, jamás, sin y tampoco. No se lematiza. |
| N2 | Preparación de texto igual a fase I; POS y lemas en minúsculas; se excluyen DET, ADP, CCONJ, SCONJ, PRON, puntuación y SYM, y formas sin caracteres alfanuméricos. No usa la lista de stopwords. Replica la política lingüística de fase I. |

## Negación y vocabulario literario
N1 conserva explícitamente seis marcadores de negación para evitar borrarlos por stopwords. N2 puede retirar ni (conjunción) y sin (preposición), y su conservación de otros términos depende del etiquetado; no debe afirmarse que conserva toda la negación. Se mantiene esta política como comparación heredada, sin modificar sus reglas tras ver test.

N0 conserva formas literarias y nombres originales; N1 conserva formas flexionadas en minúsculas; N2 reúne flexiones mediante lemas, pero puede introducir errores en arcaísmos, nombres y usos literarios. Ninguna política comprende por sí sola ironía, metáfora ni el alcance de la negación. No se eliminan tildes ni se aplica stemming.

## Documentos vacíos
Conservar las 300 filas por configuración, IDs y splits; marcar n_tokens=0/is_empty=1 sin inventar un token de relleno. Los futuros vectorizadores pueden producir nuevos ceros por vocabulario o umbrales: deberán registrarse y tratarse de forma explícita por algoritmo, sin cambiar las particiones. Los resúmenes de esta fase son descriptivos, no selección por desempeño.

## Integración futura
Usar Preprocesador.tokens(text, configuración) como tokenizador o Preprocesador como preprocesador, preservando los tokens sin un segundo filtrado implícito. En particular, N0 necesita conservar puntuación y mayúsculas en el vectorizador para ser una línea base fiel. No ajustar vocabulario, IDF, SVD ni hiperparámetros con dev/test.

Versiones, recursos exactos de stopwords y huellas: config/preprocesamiento.json. Ejecución: usar Python con spaCy 3.8.16 y es_core_news_sm 3.8.0 y ejecutar scripts/03_preprocesar.py. El entorno existente de fase I se utilizó como intérprete sin modificar sus archivos; el entorno independiente de fase II se preparará con las dependencias de modelado.

## Ejemplos inspeccionados
'''
    for e in examples:
        text += '\n### ' + e['id'] + '\n\nOriginal: ' + e['original'] + '\n'
        for c in ('N0', 'N1', 'N2'):
            text += '\n' + c + ': ' + (e[c] or '[VACÍO]') + '\n'
    (ROOT / 'documentacion/PREPROCESAMIENTO.md').write_text(text, encoding='utf-8')
    print(json.dumps({k: {'documentos': v['documentos'], 'vacios': len(v['ids_vacios'])} for k, v in stats.items()}, indent=2))
    print(json.dumps(examples[0], ensure_ascii=False))

if __name__ == '__main__':
    main()
