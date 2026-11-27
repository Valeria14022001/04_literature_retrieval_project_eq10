"""Genera particiones por libro sin ajustar representaciones ni modelos."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import random

ROOT = Path(__file__).resolve().parents[1]
SEED = 0

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def generate():
    source = ROOT / 'datos/originales/literature_raw_corpus.tsv'
    with source.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, delimiter='\t')
        columns = reader.fieldnames
        rows = list(reader)
    required = ['fragment_id', 'book_id', 'title', 'author', 'text']
    if not columns or not set(required).issubset(columns) or 'split' in columns:
        raise ValueError('Esquema de entrada inesperado.')
    if not rows or any(not r.get(k, '').strip() for r in rows for k in required):
        raise ValueError('Campos requeridos vacíos.')
    ids = [r['fragment_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('IDs duplicados.')
    manifest = json.loads((ROOT / 'documentacion/manifiesto_base.json').read_text(encoding='utf-8'))
    if sha(source) != manifest['sha256_corpus'] or len(rows) != 300:
        raise ValueError('El corpus no coincide con la base congelada.')
    sizes = Counter(r['book_id'] for r in rows)
    # Solo tamaños e IDs de libro: no se consultan texto, qrels ni métricas.
    # Cinco obras para dev y cinco para test; las 23 restantes para train.
    rng = random.Random(SEED)
    books = sorted(sizes)
    best = None
    for attempt in range(20000):
        order = books.copy()
        rng.shuffle(order)
        assignment = {b: ('dev' if i < 5 else 'test' if i < 10 else 'train') for i, b in enumerate(order)}
        counts = Counter()
        for b, n in sizes.items():
            counts[assignment[b]] += n
        score = sum((counts[s] - len(rows) * p) ** 2 for s, p in [('train', .7), ('dev', .15), ('test', .15)])
        if best is None or score < best[0]:
            best = score, assignment, attempt + 1
        if score == 0:
            break
    _, assignment, attempts = best
    output = [dict(r, split=assignment[r['book_id']]) for r in rows]
    split_ids = {s: {r['fragment_id'] for r in output if r['split'] == s} for s in ('train', 'dev', 'test')}
    split_books = {s: {r['book_id'] for r in output if r['split'] == s} for s in split_ids}
    for a, b in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]:
        if split_ids[a] & split_ids[b] or split_books[a] & split_books[b]:
            raise ValueError('Solapamiento entre particiones.')
    fields = required + ['split'] + [c for c in columns if c not in required]
    target = ROOT / 'datos/procesados/documents.tsv'
    import io
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields, delimiter='\t', lineterminator='\n')
    writer.writeheader()
    writer.writerows(output)
    data = buffer.getvalue().encode('utf-8')
    if target.exists() and target.read_bytes() != data:
        raise ValueError('documents.tsv existente difiere; versionar antes de cambiar.')
    target.write_bytes(data)
    with target.open(encoding='utf-8', newline='') as f:
        restored = list(csv.DictReader(f, delimiter='\t'))
    if len(restored) != len(rows) or any(any(old[c] != new[c] for c in columns) for old, new in zip(rows, restored)):
        raise ValueError('No se preservaron los valores originales.')
    report = {
        'version': 'particiones_v1', 'seed': SEED,
        'procedimiento': 'Permutaciones de book_id ordenados con random.Random(0); 5 libros dev, 5 test, resto train. Hasta 20000 candidatos; minimizar desviación cuadrática de 70/15/15 por fragmentos, primer empate conservado; detener al lograr objetivo exacto.',
        'candidatos_hasta_seleccion': attempts,
        'criterio': 'Únicamente tamaños y book_id; sin usar contenido, relevancia ni desempeño.',
        'entrada_modelos': 'text', 'target': None,
        'sha256_corpus': sha(source), 'sha256_documents': sha(target),
        'sha256_script': sha(Path(__file__)),
        'particiones': {s: {'fragmentos': len(split_ids[s]), 'porcentaje': 100 * len(split_ids[s]) / len(rows), 'libros': len(split_books[s]), 'book_ids': sorted(split_books[s])} for s in split_ids},
        'validaciones': {'ids_unicos': True, 'campos_requeridos_completos': True, 'textos_no_vacios': True, 'fragmentos_disjuntos': True, 'libros_disjuntos': True, 'todos_los_campos_originales_preservados': True, 'corpus_base_sin_cambios': sha(source) == manifest['sha256_corpus']},
        'limitaciones': ['No se agrupa por autor; un autor puede estar en varias particiones.', 'No se estratifica por temas ni se usan etiquetas.', 'Las incidencias heredadas siguen vigentes.'],
        'uso': 'Ajustar transformaciones/modelos solo con train; seleccionar con dev; reservar test para evaluación final. No reutilizar matrices de fase I.'
    }
    (ROOT / 'documentacion/reporte_particiones.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['particiones'], ensure_ascii=False, indent=2))
    print('SHA-256 documents.tsv:', report['sha256_documents'])

if __name__ == '__main__':
    generate()
