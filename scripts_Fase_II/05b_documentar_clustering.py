"""Informe interpretativo y validaciones de artefactos del paso 5."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import joblib
import numpy as np
from scipy import sparse
from sklearn.metrics import silhouette_score
from clustering_core import espacio_modelo, centroides, asignar_aproximado, DistanciasEntreFilas
from threadpoolctl import threadpool_limits

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f,delimiter='\t'))
def write(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader();writer.writerows(rows)

def main():
    out=ROOT/'resultados/clustering'
    metrics=read(out/'experiments.tsv'); profiles=read(out/'cluster_profiles.tsv')
    words=read(out/'cluster_words.tsv'); passages=read(out/'representative_passages.tsv')
    assignments=read(out/'clustering_results.tsv')
    summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    # Revisión exploratoria explícita, distinta de selección final del paso 7.
    selected={}
    for algo in ('KMeans','Agglomerative'):
        valid=[r for r in metrics if r['algorithm']==algo and r['silhouette_dev'] and int(r['min_train_cluster'])>=5 and float(r['max_train_fraction'])<=.6 and float(r['stability_subsample_ARI'])>=.3]
        selected[algo]=max(valid,key=lambda r:(float(r['silhouette_dev']),float(r['stability_subsample_ARI'])))
    summary['preferred_exploratory']=selected
    summary['selection_rule']='Revisión exploratoria posterior a los ensayos, no pre-registrada ni selección final: silhouette dev mayor entre candidatos con min train>=5, fracción máxima train<=.6 y estabilidad de submuestreo ARI>=.3. Un grupo sin asignaciones dev no se elimina artificialmente: dev contiene obras distintas. Comprobar mezcla de obras/personajes antes de paso 7. No comparar directamente silhouette entre espacios o distancias diferentes.'
    summary['original_first_pass_diagnostic']='El criterio inicial exigía al menos 2 dev por grupo, no encontró candidato aglomerativo equilibrado y recurrió al máximo silhouette (C044). La revisión descarta ese agrupamiento 194/16 como excesivamente concentrado; conserva todos los ensayos y documenta el ajuste usando solo train/dev.'
    # La ejecución futura debe aplicar la misma revisión exploratoria.
    script=ROOT/'scripts/05_comparar_clustering.py'
    code=script.read_text(encoding='utf-8')
    code=code.replace("and all(n>=2 for n in json.loads(r['dev_sizes']))", "and r['stability_subsample_ARI']>=.3")
    old='Silhouette dev mayor entre candidatos con min train>=5, max fracción train<=.6 y al menos 2 dev por grupo; desempate estabilidad. Si ninguno cumple, candidato con silhouette dev definido. Revisar semántica antes de selección final. Comparar algoritmos con cautela: dev aglomerativo es aproximado y espacios/métricas varían.'
    code=code.replace(old,summary['selection_rule'])
    script.write_text(code,encoding='utf-8')
    summary['sha256_script']=sha(script)
    docs=read(ROOT/'datos/procesados/documents.tsv')
    train=[r for r in docs if r['split']=='train']; dev=[r for r in docs if r['split']=='dev']
    byid={r['fragment_id']:r for r in docs}
    # Validación independiente de silhouette, asignación y correspondencia.
    for algo,row in selected.items():
        eid=row['experiment_id'];norm=row['normalizacion']
        prep=read(ROOT/f'datos/procesados/preprocesamiento/{norm}.tsv')
        values={s:[r['tokens_json'] for r in prep if r['split']==s] for s in ('train','dev')}
        pipe=joblib.load(ROOT/f'modelos/clustering/{eid}.joblib')
        X=espacio_modelo(pipe,values['train']);D=espacio_modelo(pipe,values['dev'])
        labels=np.array([int(r['cluster_id']) for r in assignments if r['experiment_id']==eid and r['split']=='train'])
        labels_dev=np.array([int(r['cluster_id']) for r in assignments if r['experiment_id']==eid and r['split']=='dev'])
        assert np.isclose(silhouette_score(X,labels,metric=row['metric_silhouette']),float(row['silhouette_train']))
        assert np.isclose(silhouette_score(D,labels_dev,metric=row['metric_silhouette']),float(row['silhouette_dev']))
        if algo=='KMeans':
            assert np.array_equal(pipe.predict(values['dev']),labels_dev)
        else:
            assert not hasattr(pipe,'predict')
            assert np.array_equal(asignar_aproximado(D,centroides(X,labels),row['metric_silhouette']),labels_dev)
        gram='1-1';representation_id=f"{norm}_{gram}_filtrado_tfidf"
        original_steps=list(pipe.named_steps).index('tfidf')+1
        original=pipe[:original_steps].transform(values['train'])
        previous=sparse.load_npz(ROOT/f'datos/procesados/representaciones/{representation_id}/train.npz')
        delta=original-previous
        assert not delta.nnz or np.max(np.abs(delta.data))<1e-12
    d=DistanciasEntreFilas('cosine').fit_transform(np.array([[1.,0.],[0.,1.],[1.,1.]]))
    assert np.allclose(d,d.T) and np.allclose(np.diag(d),0) and np.all(d>=0)
    assert len(assignments)==48*255 and {r['split'] for r in assignments}=={'train','dev'}
    assert all(byid[r['fragment_id']]['split']==r['split'] for r in assignments)
    assert all(byid[r['fragment_id']]['text']==r['text'] for r in passages)
    for profile in profiles:
        eid=profile['experiment_id'];cluster=profile['cluster_id']
        reps=[r for r in passages if r['experiment_id']==eid and r['cluster_id']==cluster]
        assert len(reps)==min(3,int(profile['size']))
        assert len({r['fragment_id'] for r in reps})==len(reps)
        assert all(any(a['experiment_id']==eid and a['cluster_id']==cluster and a['split']=='train' and a['fragment_id']==r['fragment_id'] for a in assignments) for r in reps)
    inherited=json.loads((ROOT/'documentacion/manifiesto_base.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/e['destino'])==e['sha256'] for e in inherited['archivos'])
    repr_manifest=json.loads((ROOT/'config/representaciones.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/p)==value for p,value in repr_manifest['archivos'].items())
    summary['validations'].update({'preferred_silhouette_independently_recomputed':True,'preferred_assignments_recomputed':True,'preferred_word_matrices_equal_step4':True,'representatives_unique_and_in_cluster':True,'base_and_step4_artifacts_unchanged':True})
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    # Indicios de personajes/entidades revisados a partir de las palabras y pasajes.
    cues=['Gregorio','Ramsay','Swann','Odette',"D'Artagnan",'Athos','Milady','Holmes','Silver','Hawkins']
    cue_rows=[]
    import re
    for row in selected.values():
        eid=row['experiment_id']
        for profile in [p for p in profiles if p['experiment_id']==eid]:
            members=[byid[a['fragment_id']] for a in assignments if a['experiment_id']==eid and a['split']=='train' and a['cluster_id']==profile['cluster_id']]
            for cue in cues:
                n=sum(bool(re.search(r'(?<!\w)'+re.escape(cue)+r'(?!\w)',r['text'],flags=re.IGNORECASE)) for r in members)
                if n:
                    cue_rows.append({'experiment_id':eid,'cluster_id':profile['cluster_id'],'lexical_cue':cue,'documents_with_cue':n,'cluster_size':len(members),'note':'indicio lexical revisado; no NER ni tema validado'})
    write(out/'character_cues.tsv',cue_rows)
    interpretations={
        ('C005','0'):'Grupo mixto de narración e interioridad. F0184 describe la experiencia corporal de Gregorio y F0005 los pensamientos del señor Ramsay. Los nombres Gregorio/Ramsay/Swann y formas funcionales pesan en el vocabulario; no basta para afirmar un tema único.',
        ('C005','1'):'Grupo mixto con primera persona y conversación. F0122 contiene la disputa sobre el retrato de Goethe y F0061 una confesión familiar. Las formas me/mi/yo/usted sugieren voz y diálogo más que un motivo literario homogéneo.',
        ('C005','2'):'Grupo mixto influido por diálogo y puntuación. F0232 combina malestar de Emma con una escena social; F0036 muestra un enfrentamiento verbal en Cumbres Borrascosas. No comparten necesariamente tema pese a su proximidad léxica.',
        ('C005','3'):'Los 16 miembros proceden de El sabueso de los Baskerville y La isla del tesoro, ocho de cada obra. F0146 trata una pista y un retrato, mientras F0176 presenta a Silver y su loro. á/ó/Vd. y los nombres sugieren una influencia fuerte de edición/ortografía y obra, además de aventura o investigación.',
        ('C042','0'):'Grupo amplio de 118 pasajes y 16 obras. F0122 y F0059 muestran conversación, conflicto y relato de experiencias, pero son escenas diferentes. El grupo reúne vocabulario narrativo general; no se etiqueta como un tema unitario.',
        ('C042','1'):'Los 17 miembros son de Los tres mosqueteros. D’Artagnan, Athos, Milady y cardenal, junto con F0212 (advertencia sobre amenazas) y F0223 (consecuencias de la muerte de Buckingham), evidencian dominio de obra/personajes. No demuestra descubrimiento de un tema transversal.',
        ('C042','2'):'Grupo mixto de 59 pasajes de ocho obras. F0232 y F0227 proceden de Madame Bovary y muestran escena social y transacción comercial. Puntuación y formas comunes dominan las diez palabras; la cercanía estilística requiere más evidencia para convertirse en interpretación temática.',
        ('C042','3'):'Mismo conjunto de 16 pasajes de las dos obras que en C005/3. F0145 trata una pista de investigación y F0176 la conversación con Silver. Las formas editoriales antiguas y nombres vuelven a ser una explicación más sólida que una etiqueta temática general.'
    }
    text='''# Comparación de agrupamiento — paso 5

## Alcance y base docente
Se adaptó `referencias/docente/clustering_texto_pipeline_svd.py`: Pipeline de representación, SVD opcional, Normalizer, KMeans, silhouette, predict y palabras en el espacio original. Se reemplazó 20 Newsgroups por los pasajes españoles y se añadieron aglomerativo, dev, experimentos controlados y exportación. No se usan etiquetas para ajustar. No se ejecutó descarga de datos del ejemplo.

Los Pipelines completos reciben tokens_json producidos exclusivamente de text. Se ajustan solo con 210 fragmentos train; los 45 dev sirven para comparación exploratoria. Los 45 test permanecen sin asignar ni evaluar en este paso. El preprocesamiento, particiones y representaciones anteriores se mantienen.

## Búsqueda realizada
48 ensayos, sin búsqueda cartesiana exhaustiva: 18 combinaciones de N0/N1/N2 × binaria/frecuencia/TF-IDF × dos algoritmos con k=4; seis variaciones de k (2,6,8); cuatro variantes SVD (50,100); cuatro comparaciones de n-gramas/umbral; cuatro ajustes KMeans; cuatro ajustes aglomerativos. Tras observar concentración y grupos unitarios, se añadieron ocho contrastes train/dev de equilibrio. El plan distingue esa ampliación exploratoria: no se presenta como pre-registrada.

KMeans usa semilla 42 y compara init k-means++/random, n_init 5/10, max_iter 100/300/600. La configuración de referencia usa n_init=5 para limitar coste, frente a 10 del ejemplo docente. El aglomerativo compara average/complete y coseno/euclidiana; Ward se usa únicamente con euclidiana y SVD denso. Para los espacios dispersos se calculan distancias entre filas y el estimador recibe metric=precomputed, sin densificar todo el vocabulario. El espacio original se conserva para interpretar.

## Evaluación y estabilidad
Silhouette indica espacio y distancia por ensayo. KMeans minimiza distancias euclidianas; su silhouette usa coseno como el ejemplo docente. Ward usa silhouette euclidiano en SVD+L2. No comparar sus valores como si fueran la misma escala experimental. La estabilidad es ARI respecto al agrupamiento completo en tres submuestras train del 80% (semillas 11/22/33) con representación fija; para KMeans se añaden semillas 7/21 sobre train completo. Esto no evalúa estabilidad de toda la preparación del corpus.

KMeans asigna dev mediante predict nativo. El aglomerativo conserva sus etiquetas train; dev se asigna por el centroide medio train más cercano con la distancia indicada. Es una aproximación adicional y no reproduce el procedimiento jerárquico ni representa predict nativo. No se vuelve a ajustar sobre dev o test. Si todos los dev caen en un grupo, silhouette se registra vacío/no definido, no cero.

## Candidatos para revisión del paso 7
La revisión exploratoria combina silhouette dev con tamaño mínimo train de cinco, grupo máximo del 60% y estabilidad ARI de al menos .3. Estos umbrales son decisiones de revisión posteriores a la exploración, no una prueba de calidad semántica. Los grupos pueden recibir pocos o ningún pasaje dev porque se separó por libro. La selección final se realizará junto con el resto de evidencia en el paso 7.

| Algoritmo / ensayo | Configuración | Grupos train | Grupos dev | Silhouette train | Silhouette dev | ARI submuestreo |
|---|---|---|---|---:|---:|---:|
'''
    for algo,r in selected.items():
        text+=f"| {algo} / {r['experiment_id']} | {r['normalizacion']}, TF-IDF, SVD={r['svd']}, {r['metric_silhouette']} | {r['train_sizes']} | {r['dev_sizes']} | {float(r['silhouette_train']):.4f} | {float(r['silhouette_dev']):.4f} | {float(r['stability_subsample_ARI']):.4f} |\n"
    text+='''
Los mayores silhouette aislados no bastan: C027 tiene silhouette dev .6141, pero 152/210 train están en un grupo y dev ocupa solo dos de cuatro grupos; C044 llega a .6344 en dev con una aproximación que separa 194/16 train. Se conserva como diagnóstico, pero no se recomienda como agrupamiento equilibrado. C042 tiene un grupo dev con un solo pasaje: su contribución a silhouette es cero y la métrica necesita cautela.

## Interpretación de los candidatos
Las siguientes lecturas se apoyan en palabras, metadatos y fragmentos representativos. Son revisión asistida de evidencia, no validación humana independiente. Los IDs de cluster son arbitrarios y no se alinean automáticamente entre experimentos.
'''
    for row in selected.values():
        eid=row['experiment_id']
        for g in [p for p in profiles if p['experiment_id']==eid]:
            c=g['cluster_id']; reps=[r for r in passages if r['experiment_id']==eid and r['cluster_id']==c]
            top=[r['word'] for r in words if r['experiment_id']==eid and r['cluster_id']==c]
            text+=f"\n### {eid}, grupo {c} ({g['size']} pasajes)\n\nDiez palabras: {', '.join(top)}.\n\nPasajes: "+', '.join(r['fragment_id']+' — '+r['title'] for r in reps)+'.\n\n'+interpretations[(eid,c)]+'\n'
            text+=f"\nObra más frecuente: {g['top_book']} ({float(g['top_book_fraction']):.1%}); autor más frecuente: {g['top_author']} ({float(g['top_author_fraction']):.1%}).\n"
    text+='''
## Balance y efectos de la representación
N0 conserva palabras funcionales y puntuación: ambos candidatos equilibrados conservan ese sesgo estilístico. N1/N2 ayudan a mostrar contenido, pero no garantizan grupos temáticos; con N2 Ward, por ejemplo, C040 separa dos grupos puros de obra (Los tres mosqueteros y Por el camino de Swann), un grupo grande mixto y otro de dos ediciones antiguas. No se concluye que una mayor limpieza siempre mejore el agrupamiento.

Las representaciones binarias/de frecuencia y TF-IDF se compararon con iguales k y umbrales en los primeros 18 ensayos. Cada valor debe leerse junto con tamaños y estabilidad. Los contrastes de unigramas+bigramas y vocabulario amplio se mantienen en la tabla completa, sin seleccionar por test. Los max_iter 100/300/600 no cambiaron el resultado de la referencia KMeans, que convergió en seis iteraciones; aumentar el límite por sí solo no mejora esos grupos.

Hay grupos unitarios en ensayos exploratorios: se reporta el único pasaje disponible y la excepción en summary.json. Nunca se duplica un pasaje para aparentar dos ejemplos. En los dos candidatos recomendados se entregan tres pasajes distintos por grupo, y diez palabras por grupo. Se conservan las configuraciones degeneradas como evidencia de limitación, no como modelos finales.

Los candidatos capitalizados en cluster_profiles.tsv son una heurística que incluye comienzos de oración y no identifica personajes con fiabilidad. character_cues.tsv contiene frecuencias documentales de diez nombres/indicios revisados en los candidatos; tampoco es NER ni una anotación temática. Las tablas por obra y autor permiten comprobar concentración sin usar esas columnas como características.

## Archivos y reproducción
- scripts/05_comparar_clustering.py y scripts/clustering_core.py: implementación.
- config/clustering_plan.json: ensayos, semilla y protocolo.
- resultados/clustering/experiments.tsv: métricas e hiperparámetros de los 48 ensayos.
- resultados/clustering/clustering_results.tsv: 12 240 asignaciones train/dev con tipo de asignación explícito.
- cluster_words.tsv, representative_passages.tsv: palabras y textos originales completos.
- cluster_profiles.tsv, metadata_contingency.tsv, character_cues.tsv: tamaños y confusores.
- modelos/clustering/: Pipelines completos y centroides auxiliares del aglomerativo.
- summary.json: limitaciones, candidatos, versiones y validaciones.

Desde la raíz: `.venv/Scripts/python.exe scripts/05_comparar_clustering.py`. Importar scripts/representaciones.py y scripts/clustering_core.py al cargar modelos con joblib desde otra ubicación. El Pipeline aglomerativo no tiene predict: cargar su archivo _approx.joblib para la regla adicional documentada. No ejecutar fit_predict con test.

Los resultados son exploratorios, con solo 23 obras train y cinco dev. La separación por libro plantea generalización a obras nuevas, y los errores editoriales heredados pueden ser señales fuertes de agrupamiento. No hay evidencia suficiente para declarar que los grupos sean géneros o temas literarios. Prueba queda pendiente para el paso 8.
'''
    (ROOT/'documentacion/CLUSTERING.md').write_text(text,encoding='utf-8')
    # Registro global de ensayos, preparado para añadir las tareas restantes.
    write(ROOT/'resultados/experimentos/clustering.tsv',metrics)
    check=ROOT/'documentacion/CHECKLIST.md'
    s=check.read_text(encoding='utf-8').replace('- [ ] 5. Comparar K-Means y agrupamiento aglomerativo.', '- [x] 5. Comparar K-Means y agrupamiento aglomerativo.')
    if '## Paso 5. Agrupamiento' not in s:
        s+='''
## Paso 5. Agrupamiento
- [x] Adaptar y conservar referencia docente.
- [x] Comparar ambos algoritmos, normalizaciones y representaciones.
- [x] Variar k, init, n_init, max_iter, linkage y metric con combinaciones válidas.
- [x] Comparar SVD y normalización con ajuste exclusivo en train.
- [x] Registrar silhouette, tamaños y estabilidad.
- [x] Exportar diez palabras por grupo y tres pasajes en candidatos; documentar grupos unitarios exploratorios.
- [x] Revisar mezcla de obras/autores y señales de personajes/edición.
- [x] Distinguir predict nativo de aproximación aglomerativa.
- [x] Verificar artefactos e integridad; mantener test reservado.
'''
    check.write_text(s,encoding='utf-8')
    p=ROOT/'README.md';s=p.read_text(encoding='utf-8')
    s=s.replace('Pasos 1, 2, 3 y 4 completados:', 'Pasos 1–5 completados:')
    s=s.replace('no se han entrenado modelos de agrupamiento o temas.', 'se compararon modelos de agrupamiento con train/dev. Los modelos de temas y la evaluación final de test están pendientes.')
    if '## Agrupamiento' not in s:
        s+='\n## Agrupamiento\n48 ensayos basados en el ejemplo docente. Resultados, estabilidad, palabras y pasajes: `resultados/clustering/`. Informe y limitaciones: `documentacion/CLUSTERING.md`. Candidatos exploratorios C005 (KMeans) y C042 (aglomerativo); su silhouette dev usa espacios/distancias y tipos de asignación diferentes. Test reservado. Selección final pendiente en paso 7.\n'
    p.write_text(s,encoding='utf-8')
    files=list(out.glob('*'))+list((ROOT/'modelos/clustering').glob('*.joblib'))+[ROOT/'scripts/05_comparar_clustering.py',ROOT/'scripts/clustering_core.py',ROOT/'config/clustering_plan.json',ROOT/'documentacion/CLUSTERING.md']
    (ROOT/'documentacion/manifiesto_clustering.json').write_text(json.dumps({p.relative_to(ROOT).as_posix():sha(p) for p in files if p.is_file()},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'trials':len(metrics),'assignments':len(assignments),'preferred':{k:v['experiment_id'] for k,v in selected.items()},'validations':summary['validations']},indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
