"""Verificación de resultados e informe cualitativo de LDA/NMF."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import csv
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f,delimiter='\t'))

def main():
    out=ROOT/'resultados/temas'
    summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    experiments=read(out/'experiments.tsv');words=read(out/'topic_words.tsv');reps=read(out/'representative_passages.tsv');weights=read(out/'topic_results.tsv');profiles=read(out/'topic_profiles.tsv')
    docs=read(ROOT/'datos/procesados/documents.tsv');byid={r['fragment_id']:r for r in docs}
    parts={s:[r for r in docs if r['split']==s] for s in ('train','dev')}
    success=[r for r in experiments if r['status']=='ok']
    for r in success:
        eid=r['experiment_id'];k=int(r['n_components'])
        factor=np.load(out/eid/'factors.npz')
        assert factor['train'].shape==(210,k) and factor['dev'].shape==(45,k)
        assert len([x for x in words if x['experiment_id']==eid])==10*k
        assert len([x for x in reps if x['experiment_id']==eid])==3*k
        assert len([x for x in weights if x['experiment_id']==eid])==255*k
        for s in ('train','dev'):
            rows=[x for x in weights if x['experiment_id']==eid and x['split']==s]
            restored=np.array([float(x['topic_weight']) for x in rows]).reshape(len(parts[s]),k)
            normalized=np.array([float(x['row_normalized_weight']) for x in rows]).reshape(len(parts[s]),k)
            assert np.array_equal(restored,factor[s])
            assert np.isfinite(restored).all() and np.all(restored>=0)
            assert all(x['fragment_id']==parts[s][i//k]['fragment_id'] for i,x in enumerate(rows))
            sums=restored.sum(axis=1)
            assert np.allclose(normalized.sum(axis=1)[sums>0],1)
            if r['algorithm']=='LDA':assert np.allclose(sums,1)
        for topic in range(k):
            expected=np.argsort(-factor['train'][:,topic],kind='stable')[:3]
            actual=[x for x in reps if x['experiment_id']==eid and int(x['topic_id'])==topic]
            assert [x['fragment_id'] for x in actual]==[parts['train'][i]['fragment_id'] for i in expected]
            assert all(x['text']==byid[x['fragment_id']]['text'] for x in actual)
    assert {r['split'] for r in weights}=={'train','dev'}
    # Recalcular perplejidad e IDF en las referencias cualitativas T005/T006.
    for eid in ('T005','T006'):
        pipe=joblib.load(ROOT/f'modelos/temas/{eid}.joblib')
        pre=read(ROOT/'datos/procesados/preprocesamiento/N2.tsv')
        values={s:[r['tokens_json'] for r in pre if r['split']==s] for s in ('train','dev')}
        X=pipe[:-1].transform(values['train']);D=pipe[:-1].transform(values['dev'])
        factors=np.load(out/eid/'factors.npz');W=factors['train'];H=factors['components'];WD=factors['dev']
        row=next(r for r in success if r['experiment_id']==eid)
        assert np.allclose(pipe.transform(values['dev']),WD)
        if eid=='T005':
            assert np.isclose(pipe.named_steps['topic_modeling'].perplexity(D),float(row['dev_metric']))
        else:
            counts=pipe[:2].transform(values['train']).tocsr();binary=counts.copy();binary.data[:]=1
            df=np.asarray(binary.sum(axis=0)).ravel()
            assert np.allclose(pipe.named_steps['tfidf'].idf_,np.log(211/(1+df))+1)
            from importlib.util import spec_from_file_location,module_from_spec
            spec=spec_from_file_location('topic_runner',ROOT/'scripts/06_comparar_temas.py');mod=module_from_spec(spec);spec.loader.exec_module(mod)
            direct=np.linalg.norm(D[:3].toarray()-WD[:3]@H)
            assert np.isclose(mod.reconstruction(D[:3],WD[:3],H),direct)
            assert np.isclose(mod.reconstruction(D,WD,H),float(row['dev_metric']))
    # No se alteran los artefactos anteriores ni los del agrupamiento.
    for manifest_name in ('manifiesto_clustering.json',):
        manifest=json.loads((ROOT/'documentacion'/manifest_name).read_text(encoding='utf-8'))
        assert all(sha(ROOT/p)==v for p,v in manifest.items())
    validations={'factor_exports_exact':True,'all_IDs_and_splits_correct':True,'three_representatives_ranked_by_raw_weight':True,'representative_texts_original':True,'LDA_perplexity_recomputed':True,'NMF_IDF_and_reconstruction_independently_checked':True,'no_test_assignments':True,'clustering_artifacts_unchanged':True}
    (out/'verification.json').write_text(json.dumps(validations,indent=2)+'\n',encoding='utf-8')
    analyses={
        ('T005',0):'Afectividad y descripción corporal, mezcladas con nombres. F0300 y F0297 muestran la relación con María Rosario; amor/alma/ojos apoyan una lectura afectiva, pero los dos ejemplos pertenecen a Sonata de primavera. Pepita introduce otra obra: la coherencia no demuestra un tema transversal validado.',
        ('T005',1):'Vocabulario narrativo y social muy general. F0175 describe preparativos de una expedición y F0042 una relación de dominación y educación en Cumbres Borrascosas. La coincidencia señor/hombre/día/amigo no sostiene un motivo único: tema difuso y mezcla de escenas.',
        ('T005',2):'Pensamiento, percepción y vida cotidiana. F0185 presenta la economía familiar de Gregorio y F0004 las aspiraciones de Tansley. Puede sugerir interioridad y condiciones de vida, pero pensar/querer/dar/casa también son palabras generales; se solapa con otros temas de LDA.',
        ('T005',3):'Mezcla de vocabularios de obras/personajes. F0162 y F0157 se relacionan con Cornelius, Rosa y Boxtel en El tulipán negro; luna/principito/Micawber en la lista indican otros universos narrativos. No se asigna una etiqueta temática única a esta mezcla.',
        ('T006',0):'Factor residual amplio de vida cotidiana e interioridad. F0005 muestra pensamientos del señor Ramsay y F0228 la experiencia de Emma. Aunque Gregorio aparece en las palabras, estos ejemplos no son del mismo personaje ni obra: el factor reúne vocabulario narrativo general.',
        ('T006',1):'Investigación y edición antigua, con fuerte señal de obra. F0143 y F0146 pertenecen a El sabueso de los Baskerville y describen la leyenda, pistas y un retrato. Holmes/Mortimer/páramo dan coherencia local; á y ar sugieren también ortografía o errores lingüísticos heredados. Silver introduce vocabulario de otra obra.',
        ('T006',2):'Factor dominado por Los tres mosqueteros y sus personajes. F0223 y F0208 tratan sucesos de la corte y acciones de D’Artagnan. D’Artagnan/Athos/Milady/cardenal facilitan interpretar la obra, pero no prueban un tema literario independiente de sus nombres.',
        ('T006',3):'Factor dominado por Por el camino de Swann. F0277 expresa celos y sufrimiento; F0278 muestra conversación social sobre arte. Swann/Odette/Verdurin permiten reconocer el universo narrativo, pero la diversidad de escenas muestra que el factor agrupa principalmente por obra/personajes.'
    }
    text='''# LDA frente a NMF — paso 6

## Alcance y adaptación docente
Se conserva `referencias/docente/lda_pipeline.py`. Se reutiliza su estructura CountVectorizer → LatentDirichletAllocation, semilla 42, palabras por tema, perplejidad y distribución temática. Se adapta el corpus a español, los tokens a N0/N1/N2 y la evaluación a train/dev por libro. Se extiende el patrón a TF-IDF → NMF. No se usa SVD, clasificación supervisada ni etiquetas para ajustar; título/autor/obra solo interpretan salidas.

Los 210 pasajes train ajustan representación y modelo; los 45 dev reciben transform. Los 45 test no se transformaron ni evaluaron en este paso. El entorno es el mismo entorno independiente del paso 4, sin nuevas dependencias.

## Búsqueda y parámetros
32 ensayos: 31 del plan inicial y una variante reducida de regularización después de detectar colapso de componentes. Se varían normalización; unigramas/unigramas+bigramas; umbrales docente (min_df=3, max_df=.85), filtrado (2,.95) y amplio (1,1.0); siempre con max_features=5000 tomado del ejemplo del profesor. Son representaciones nuevas ajustadas con train, sin alterar las matrices anteriores.

Se comparan 2/4/6/8 temas. LDA prueba max_iter=15/30/50, batch/online y priors por defecto (1/k) frente a doc_topic_prior=.1 y topic_word_prior=.01, separados y combinados. NMF prueba max_iter=100/200/400, nndsvda/nndsvd/random, alpha_W=0/.0001, alpha_H=0/.01 y l1_ratio=0/.5. T032 reduce alpha_W a .000001 y alpha_H a .00001 con l1_ratio=.5 para contrastar el colapso T031. No se realizó búsqueda exhaustiva ni se seleccionó un ganador usando test.

## Métricas y límites de comparación
- LDA: perplejidad train/dev. Solo comparar ensayos LDA con el mismo comparison_group, vocabulario y corpus de evaluación. No usar valores de normalizaciones o vocabularios diferentes para declarar superioridad.
- NMF: norma Frobenius ||X-WH||, calculada de nuevo con los factores de transform; no incluye el término de regularización del objetivo. Comparar solo sobre la misma representación, documentos y escala. El valor puede diferir del atributo reconstruction_err_ del ajuste porque se vuelve a inferir W.
- Coherencia documental UMass: promedio de 45 pares ordenados de las diez palabras principales, log((D(w_m,w_l)+1)/D(w_l)), con coocurrencia binaria por documento de train. Es una medida auxiliar sensible a stopwords, nombres y frecuencia; no demuestra coherencia semántica y no equivale a una ventana léxica.
- Redundancia: Jaccard medio y máximo entre conjuntos de diez palabras de cada pareja de temas. Menor solapamiento no garantiza temas mejores.

La perplejidad y Frobenius no se comparan numéricamente entre sí. Los pesos LDA suman uno. En NMF topic_weight contiene factores crudos no negativos; row_normalized_weight divide por la suma de cada fila solo para visualización relativa, sin convertirlos en probabilidades calibradas. Los pasajes se ordenan por peso crudo dentro de cada tema, no comparando escalas entre temas.

## Referencias cualitativas de cuatro temas
T005 y T006 usan N2, unigramas y los umbrales docentes. Son referencias comparables para explicar efectos, no selección final del paso 7.

| Ensayo | Método | Métrica propia dev | UMass train medio | Jaccard top10 medio |
|---|---|---:|---:|---:|
'''
    for eid in ('T005','T006'):
        r=next(r for r in success if r['experiment_id']==eid)
        text+=f"| {eid} | {r['algorithm']} ({r['metric']}) | {float(r['dev_metric']):.4f} | {float(r['mean_umass_train']):.4f} | {float(r['mean_top10_jaccard']):.4f} |\n"
    text+='\nLas interpretaciones siguientes son revisión asistida de las palabras y pasajes; no validación humana independiente. Los temas tienen IDs arbitrarios y no se alinean por número entre algoritmos.\n'
    for eid in ('T005','T006'):
        for topic in range(4):
            ws=[r['word'] for r in words if r['experiment_id']==eid and int(r['topic_id'])==topic]
            ps=[r for r in reps if r['experiment_id']==eid and int(r['topic_id'])==topic]
            profile=next(r for r in profiles if r['experiment_id']==eid and int(r['topic_id'])==topic)
            text+=f"\n### {eid}, tema {topic}\n\nDiez palabras: {', '.join(ws)}.\n\nPasajes: "+', '.join(r['fragment_id']+' — '+r['title'] for r in ps)+'.\n\n'+analyses[(eid,topic)]+'\n'
            text+=f"\nEntre los diez pasajes con mayor peso, la obra más frecuente es {profile['top10_book']} ({float(profile['top10_book_fraction']):.0%}) y el autor más frecuente {profile['top10_author']} ({float(profile['top10_author_fraction']):.0%}).\n"
    text+='''
## Pesos de cinco pasajes de desarrollo
Se eligió el primer fragmento por ID de cada obra de dev: regla determinista que cubre las cinco obras, sin buscar ejemplos por sus pesos. Tabla de las dos referencias; en NMF se muestran pesos normalizados por fila para facilitar lectura, mientras los factores originales permanecen en los TSV.

| Fragmento | Obra | LDA T005, temas 0–3 | NMF T006, factores 0–3 normalizados |
|---|---|---|---|
'''
    for fid in summary['dev_examples']:
        columns=[]
        for eid in ('T005','T006'):
            vals=[r for r in weights if r['experiment_id']==eid and r['split']=='dev' and r['fragment_id']==fid]
            columns.append(' / '.join(f"{float(r['row_normalized_weight']):.3f}" for r in vals))
        text+=f"| {fid} | {byid[fid]['title']} | {columns[0]} | {columns[1]} |\n"
    text+='''
Las obras dev no figuran en train. Una gran concentración de sus pesos en el factor narrativo general no demuestra ausencia de motivos; puede reflejar generalización limitada a libros nuevos y tópicos entrenados alrededor de nombres específicos. No convertir argmax de los temas en etiquetas correctas.

## Comparación argumentada
En las referencias, LDA produce mezclas de vocabulario narrativo, afectividad y nombres; algunos temas comparten términos generales. NMF presenta menor solapamiento top10, pero varios factores se reconocen principalmente por obra/personajes. En ambos casos hay que distinguir coherencia local de una obra de descubrimiento de motivos transversales. Los nombres propios no se eliminaron retrospectivamente tras ver resultados.

N0 conserva puntuación y palabras funcionales; su coocurrencia frecuente puede mejorar artificialmente UMass. N1/N2 hacen más visible el vocabulario de contenido sin garantizar temas interpretables. Los distintos umbrales cambian el espacio: no comparar directamente sus perplejidades o errores. Los experimentos de iteraciones, priors, inicialización y regularización quedan registrados por separado.

La selección final queda para paso 7 y debe combinar métricas dentro de grupos comparables, redundancia, concentración por obra y lectura de pasajes. Las referencias T005/T006 no se declaran ganadoras.

## Ensayos degenerados y convergencia
T031 colapsó todas sus componentes NMF a cero por regularización. Se conserva en experiments.tsv como failed_zero_components, sin pesos, palabras o pasajes ficticios ni modelo utilizable. T032 permite comprobar una regularización más débil. Las advertencias y el número real de iteraciones están registrados; no se suprimen en los resultados.

El transform de NMF es una optimización y sus tolerancias pueden depender del lote. La verificación de carga compara el mismo lote completo de desarrollo; no exige igualdad exacta de una inferencia realizada con un tamaño de lote diferente.

## Reproducibilidad y archivos
Desde la raíz, ejecutar `.venv/Scripts/python.exe scripts/06_comparar_temas.py` y después `.venv/Scripts/python.exe scripts/06b_documentar_temas.py`. Los scripts escriben en las mismas rutas; versionar antes de modificar entradas o configuraciones.

- config/temas_plan.json: parámetros y búsqueda.
- resultados/temas/experiments.tsv: métricas, grupos de comparación, estado y advertencias.
- topic_results.tsv: pesos crudos y normalizados train/dev.
- topic_words.tsv, representative_passages.tsv: diez palabras y tres textos originales por tema de cada ensayo válido.
- topic_profiles.tsv, coherence.tsv: concentración por obra/autor y coherencia.
- dev_example_weights.tsv: pesos de los cinco ejemplos en todos los ensayos válidos.
- resultados/temas/<id>/: factores, vocabulario e IDs.
- modelos/temas/: Pipelines ajustados con train.
- summary.json y verification.json: límites y controles.

No se generó perplejidad ni inferencia de test. Esa evaluación corresponde al paso 8 después de seleccionar configuraciones.
'''
    # Análisis de cambios de k y parámetros dentro del vocabulario base.
    text+='\n## Métricas dentro del vocabulario N2 de referencia\n\n| Ensayo | Método | Temas | Etapa | Métrica dev propia | UMass | Jaccard |\n|---|---|---:|---|---:|---:|---:|\n'
    group=next(r for r in success if r['experiment_id']=='T005')['comparison_group']
    for r in success:
        if r['comparison_group']==group:
            text+=f"| {r['experiment_id']} | {r['algorithm']} | {r['n_components']} | {r['stage']} | {float(r['dev_metric']):.4f} | {float(r['mean_umass_train']):.4f} | {float(r['mean_top10_jaccard']):.4f} |\n"
    (ROOT/'documentacion/TEMAS.md').write_text(text,encoding='utf-8')
    summary['independent_verification']=validations
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    p=ROOT/'documentacion/CHECKLIST.md';s=p.read_text(encoding='utf-8').replace('- [ ] 6. Comparar LDA y NMF.','- [x] 6. Comparar LDA y NMF.')
    if '## Paso 6. Temas' not in s:
        s+='''
## Paso 6. Temas
- [x] Adaptar y conservar lda_pipeline.py del profesor.
- [x] Comparar LDA/conteos y NMF/TF-IDF, sin SVD ni etiquetas.
- [x] Explorar cantidad de temas, iteraciones, priors, aprendizaje, init y regularización.
- [x] Comparar normalización y umbrales con representaciones ajustadas solo en train.
- [x] Exportar diez palabras y tres pasajes por tema de cada ensayo válido.
- [x] Mostrar pesos de cinco pasajes dev seleccionados por regla fija.
- [x] Analizar interpretabilidad, redundancia, coherencia y dominio de obra/personajes.
- [x] Registrar perplejidad/error propio y ensayo degenerado sin comparar métricas distintas.
- [x] Verificar factores y artefactos; mantener test reservado.
'''
    p.write_text(s,encoding='utf-8')
    p=ROOT/'README.md';s=p.read_text(encoding='utf-8').replace('Pasos 1–5 completados:','Pasos 1–6 completados:').replace('Los modelos de temas y la evaluación final de test están pendientes.','Se compararon LDA y NMF con train/dev; la evaluación final de test permanece pendiente.')
    if '## Modelado de temas' not in s:
        s+='\n## Modelado de temas\n32 ensayos LDA/NMF (incluido un ensayo NMF colapsado, registrado sin resultados ficticios). Políticas, métricas, temas interpretados y ejemplos dev: `documentacion/TEMAS.md`. Salidas: `resultados/temas/`; Pipelines: `modelos/temas/`. Comparación por vocabulario fijo; pesos NMF crudos y normalizados diferenciados. Selección final pendiente en paso 7 y test reservado.\n'
    p.write_text(s,encoding='utf-8')
    files=[p for p in out.rglob('*') if p.is_file()]+list((ROOT/'modelos/temas').glob('*.joblib'))+[ROOT/'scripts/06_comparar_temas.py',ROOT/'scripts/06b_documentar_temas.py',ROOT/'config/temas_plan.json',ROOT/'documentacion/TEMAS.md']
    (ROOT/'documentacion/manifiesto_temas.json').write_text(json.dumps({p.relative_to(ROOT).as_posix():sha(p) for p in files},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'trials':len(experiments),'valid':len(success),'failed':len(experiments)-len(success),'topics':len(profiles),'weight_rows':len(weights),'validation':validations},indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
