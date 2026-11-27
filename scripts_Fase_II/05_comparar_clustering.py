"""Comparación del paso 5: train/dev únicamente; nunca transforma test."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import csv
import hashlib
import importlib.metadata
import json
import time
import warnings

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score, adjusted_rand_score, pairwise_distances
from threadpoolctl import threadpool_limits

from representaciones import crear_pipeline
from clustering_core import DistanciasEntreFilas, espacio_modelo, centroides, asignar_aproximado

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'resultados/clustering'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))
def write(p, rows):
    with p.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        w.writeheader(); w.writerows(rows)
def silhouette(X, labels, metric):
    return float(silhouette_score(X, labels, metric=metric)) if 1 < len(set(labels)) < len(labels) else None
def fmt(x):
    return 'no definido' if x is None else f'{x:.4f}'

def plan():
    trials = []
    def add(stage, norm='N2', rep='tfidf', grams=(1,1), threshold='filtrado', svd=0, algo='KMeans', k=4, init='k-means++', n_init=5, max_iter=300, linkage='average', metric='cosine'):
        spec = dict(stage=stage, norm=norm, rep=rep, grams=list(grams), threshold=threshold, svd=svd, algo=algo, k=k, init=init, n_init=n_init, max_iter=max_iter, linkage=linkage, metric=metric)
        key = {a:b for a,b in spec.items() if a != 'stage'}
        if not any({a:b for a,b in t.items() if a not in ('stage','id')} == key for t in trials):
            spec['id'] = f'C{len(trials)+1:03d}'
            trials.append(spec)
    for norm in ('N0','N1','N2'):
        for rep in ('binaria','frecuencia','tfidf'):
            for algo in ('KMeans','Agglomerative'):
                add('normalizacion_representacion', norm=norm, rep=rep, algo=algo)
    for k in (2,6,8):
        for algo in ('KMeans','Agglomerative'):
            add('numero_grupos', k=k, algo=algo)
    for dimension in (50,100):
        for algo in ('KMeans','Agglomerative'):
            add('SVD_docente', svd=dimension, algo=algo)
    for algo in ('KMeans','Agglomerative'):
        add('ngramas', grams=(1,2), algo=algo)
        add('umbral', threshold='amplio', algo=algo)
    add('ajuste_KMeans', init='random')
    add('ajuste_KMeans', n_init=10)
    add('ajuste_KMeans', max_iter=100)
    add('ajuste_KMeans', max_iter=600)
    add('ajuste_aglomerativo', linkage='complete', algo='Agglomerative')
    add('ajuste_aglomerativo', metric='euclidean', algo='Agglomerative')
    add('ajuste_aglomerativo', linkage='complete', metric='euclidean', algo='Agglomerative')
    add('ajuste_aglomerativo', svd=50, linkage='ward', metric='euclidean', algo='Agglomerative')
    # Ampliación acotada tras detectar grupos unitarios y concentración en dev
    # en los primeros 40 ensayos; usa exclusivamente evidencia train/dev.
    for norm in ('N0','N1'):
        for k in (2,4):
            add('revision_equilibrio_dev', norm=norm, algo='Agglomerative', k=k, svd=50, linkage='ward', metric='euclidean')
        add('revision_equilibrio_dev', norm=norm, algo='Agglomerative', linkage='complete')
    for k in (2,6):
        add('revision_equilibrio_dev', algo='Agglomerative', k=k, svd=50, linkage='ward', metric='euclidean')
    return trials

def build(t):
    representation = crear_pipeline(t['rep'], t['grams'], 2 if t['threshold']=='filtrado' else 1, .95 if t['threshold']=='filtrado' else 1.0)
    steps = list(representation.steps)
    if t['svd']:
        steps += [('dimensionality_reduction', TruncatedSVD(n_components=t['svd'], random_state=42)), ('normalization', Normalizer())]
    if t['algo']=='KMeans':
        estimator = KMeans(n_clusters=t['k'], init=t['init'], n_init=t['n_init'], max_iter=t['max_iter'], random_state=42)
    elif t['linkage']=='ward':
        assert t['metric']=='euclidean' and t['svd']
        estimator = AgglomerativeClustering(n_clusters=t['k'], linkage='ward', metric='euclidean')
    else:
        steps += [('distancias', DistanciasEntreFilas(t['metric']))]
        estimator = AgglomerativeClustering(n_clusters=t['k'], linkage=t['linkage'], metric='precomputed')
    return Pipeline(steps+[('clustering', estimator)])

def stability(t, X, labels):
    # Robustez a submuestreo en espacio fijo de train; no refit de representación.
    values=[]
    for seed in (11,22,33):
        idx=np.sort(np.random.default_rng(seed).choice(len(labels), int(.8*len(labels)), replace=False))
        if t['algo']=='KMeans':
            model=KMeans(n_clusters=t['k'], init=t['init'], n_init=t['n_init'], max_iter=t['max_iter'], random_state=seed)
            predicted=model.fit_predict(X[idx])
        elif t['linkage']=='ward':
            predicted=AgglomerativeClustering(n_clusters=t['k'], linkage='ward', metric='euclidean').fit_predict(X[idx])
        else:
            distance=DistanciasEntreFilas(t['metric']).fit_transform(X[idx])
            predicted=AgglomerativeClustering(n_clusters=t['k'], linkage=t['linkage'], metric='precomputed').fit_predict(distance)
        values.append(float(adjusted_rand_score(labels[idx],predicted)))
    seeds=[]
    if t['algo']=='KMeans':
        for seed in (7,21):
            p=KMeans(n_clusters=t['k'], init=t['init'], n_init=t['n_init'], max_iter=t['max_iter'], random_state=seed).fit_predict(X)
            seeds.append(float(adjusted_rand_score(labels,p)))
    return values,seeds

def main():
    OUT.mkdir(exist_ok=True)
    modeldir=ROOT/'modelos/clustering'; modeldir.mkdir(exist_ok=True)
    ref=ROOT/'referencias/docente'; ref.mkdir(exist_ok=True)
    source=ref / 'clustering_texto_pipeline_svd.py'
    target=ref/source.name
    if target.exists() and sha(target)!=sha(source):
        raise ValueError('Referencia docente distinta')
    if not target.exists():
        target.write_bytes(source.read_bytes())
    docs=read(ROOT/'datos/procesados/documents.tsv')
    report=json.loads((ROOT/'documentacion/reporte_particiones.json').read_text(encoding='utf-8'))
    assert sha(ROOT/'datos/procesados/documents.tsv')==report['sha256_documents']
    train_docs=[r for r in docs if r['split']=='train']
    dev_docs=[r for r in docs if r['split']=='dev']
    inputs={}
    config=json.loads((ROOT/'config/preprocesamiento.json').read_text(encoding='utf-8'))
    for norm in ('N0','N1','N2'):
        path=ROOT/f'datos/procesados/preprocesamiento/{norm}.tsv'
        assert sha(path)==config['resultados'][norm]['sha256']
        rows=read(path)
        inputs[norm]={s:[r['tokens_json'] for r in rows if r['split']==s] for s in ('train','dev')}
        assert [(r['fragment_id'],r['split']) for r in rows]==[(r['fragment_id'],r['split']) for r in docs]
    trials=plan()
    (ROOT/'config/clustering_plan.json').write_text(json.dumps({'version':'clustering_v1','seed':42,'criterio_busqueda':'Comparaciones de un factor respecto a N2/TF-IDF/unigramas/min_df2/max_df.95/k4; plan fijado antes de métricas. SVD opcional 50/100 como ejemplo docente.','test':'reservado, no transformado ni asignado','ensayos':trials},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    metrics=[]; assignments=[]; words=[]; passages=[]; profiles=[]; contingency=[]
    for t in trials:
        start=time.perf_counter(); eid=t['id']; print(eid,t['algo'],t['stage'],flush=True)
        values=inputs[t['norm']]; pipe=build(t)
        with warnings.catch_warnings(record=True) as logged:
            warnings.simplefilter('always')
            pipe.fit(values['train'])
        labels=np.asarray(pipe.named_steps['clustering'].labels_)
        X=espacio_modelo(pipe,values['train']); D=espacio_modelo(pipe,values['dev'])
        assert X.shape[0]==210 and D.shape[0]==45
        assert np.all(np.linalg.norm(D.toarray() if hasattr(D,'toarray') else D,axis=1)>0)
        metric='cosine' if t['algo']=='KMeans' else t['metric']
        centers=centroides(X,labels)
        devlabels=pipe.predict(values['dev']) if t['algo']=='KMeans' else asignar_aproximado(D,centers,metric)
        approximation='native_predict' if t['algo']=='KMeans' else 'approx_nearest_train_centroid_'+metric
        stability_sub,stability_seed=stability(t,X,labels)
        size=np.bincount(labels,minlength=t['k'])
        devsize=np.bincount(devlabels,minlength=t['k'])
        siltrain=silhouette(X,labels,metric); sildev=silhouette(D,devlabels,metric)
        entropy=float(-sum((n/len(labels))*np.log(n/len(labels)) for n in size if n)/np.log(t['k']))
        row={'experiment_id':eid,'algorithm':t['algo'],'stage':t['stage'],'normalizacion':t['norm'],'representacion':t['rep'],'ngram_range':str(t['grams']),'threshold':t['threshold'],'svd':t['svd'],'n_clusters':t['k'],'init':t['init'] if t['algo']=='KMeans' else '', 'n_init':t['n_init'] if t['algo']=='KMeans' else '', 'max_iter':t['max_iter'] if t['algo']=='KMeans' else '', 'linkage':t['linkage'] if t['algo']=='Agglomerative' else '', 'metric_algoritmo':'euclidean' if t['algo']=='KMeans' else t['metric'],'metric_silhouette':metric,'espacio':('SVD'+str(t['svd'])+'+L2') if t['svd'] else 'palabras_'+t['rep'],'features_original':len(pipe.named_steps['conteos'].vocabulary_),'features_modelo':X.shape[1],'silhouette_train':siltrain,'silhouette_dev':sildev,'dev_assignment':approximation,'train_sizes':json.dumps(size.tolist()),'dev_sizes':json.dumps(devsize.tolist()),'min_train_cluster':int(size.min()),'max_train_fraction':float(size.max()/210),'normalized_size_entropy':entropy,'stability_subsample_ARI':float(np.mean(stability_sub)),'stability_subsample_values':json.dumps(stability_sub),'stability_seed_ARI':float(np.mean(stability_seed)) if stability_seed else '', 'stability_seed_values':json.dumps(stability_seed),'n_iter_real':int(pipe.named_steps['clustering'].n_iter_) if t['algo']=='KMeans' else '', 'warnings':'; '.join(str(w.message) for w in logged),'seconds':round(time.perf_counter()-start,3)}
        metrics.append(row)
        for split, subset, lab, note in [('train',train_docs,labels,'fit_train'),('dev',dev_docs,devlabels,approximation)]:
            assignments.extend({'fragment_id':r['fragment_id'],'split':split,'algorithm':t['algo'],'experiment_id':eid,'cluster_id':int(c),'assignment_note':note} for r,c in zip(subset,lab))
        # Espacio original anterior a SVD, como en el ejemplo del profesor.
        original_end=list(pipe.named_steps).index('conteos')+1+(1 if 'tfidf' in pipe.named_steps else 0)
        raw=pipe[:original_end].transform(values['train'])
        terms=pipe.named_steps['conteos'].get_feature_names_out()
        for c in range(t['k']):
            idx=np.where(labels==c)[0]
            mean=np.asarray(raw[idx].mean(axis=0)).ravel()
            top=np.argsort(-mean,kind='stable')[:10]
            words.extend({'experiment_id':eid,'algorithm':t['algo'],'cluster_id':c,'rank':rank,'word':terms[j],'weight':float(mean[j])} for rank,j in enumerate(top,1))
            distances=pairwise_distances(X[idx],centers[c:c+1],metric=metric).ravel()
            closest=idx[np.argsort(distances,kind='stable')[:max(2,min(3,len(idx)))]]
            for rank,i in enumerate(closest,1):
                r=train_docs[i]
                passages.append({'experiment_id':eid,'algorithm':t['algo'],'cluster_id':c,'rank':rank,'fragment_id':r['fragment_id'],'book_id':r['book_id'],'title':r['title'],'author':r['author'],'distance_to_centroid':float(distances[np.where(idx==i)[0][0]]),'text':r['text']})
            books=Counter(train_docs[i]['book_id'] for i in idx); authors=Counter(train_docs[i]['author'] for i in idx)
            book,nbook=books.most_common(1)[0]; author,nauthor=authors.most_common(1)[0]
            # Candidatos a entidades: formas capitalizadas de N0; revisión, no NER validado.
            entities=Counter()
            for i in idx:
                toks=json.loads(inputs['N0']['train'][i])
                entities.update({v for v in toks if len(v)>2 and v[0].isupper() and v.isalpha() and not v.isupper()})
            profiles.append({'experiment_id':eid,'algorithm':t['algo'],'cluster_id':c,'size':len(idx),'top_book':book,'top_book_fraction':nbook/len(idx),'top_author':author,'top_author_fraction':nauthor/len(idx),'different_books':len(books),'different_authors':len(authors),'flags':';'.join(flag for flag,condition in [('tiny',len(idx)<5),('oversized',len(idx)/210>.6),('book_dominant',nbook/len(idx)>=.6),('author_dominant',nauthor/len(idx)>=.6),('mixed_works',len(books)>3)] if condition),'capitalized_candidates':json.dumps(entities.most_common(12),ensure_ascii=False)})
            for field,counter in [('book_id',books),('author',authors)]:
                contingency.extend({'experiment_id':eid,'cluster_id':c,'metadata':field,'value':v,'count':n} for v,n in sorted(counter.items()))
        joblib.dump(pipe,modeldir/f'{eid}.joblib')
        if t['algo']=='Agglomerative':
            joblib.dump({'centroids':centers,'metric':metric,'note':approximation},modeldir/f'{eid}_approx.joblib')
        loaded=joblib.load(modeldir/f'{eid}.joblib')
        if t['algo']=='KMeans':
            assert np.array_equal(loaded.predict(values['dev']),devlabels)
        assert len(labels)==210 and sum(size)==210 and sum(devsize)==45
        if len(set(labels))!=t['k']:
            raise ValueError('Cantidad real de grupos distinta')
        write(OUT/'experiments.tsv',metrics)
    write(OUT/'clustering_results.tsv',assignments)
    write(OUT/'cluster_words.tsv',words)
    write(OUT/'representative_passages.tsv',passages)
    write(OUT/'cluster_profiles.tsv',profiles)
    write(OUT/'metadata_contingency.tsv',contingency)
    # Candidatos preferidos por algoritmo, sin proclamar calidad semántica.
    selected={}
    for algo in ('KMeans','Agglomerative'):
        valid=[r for r in metrics if r['algorithm']==algo and r['silhouette_dev'] is not None and r['min_train_cluster']>=5 and r['max_train_fraction']<=.6 and r['stability_subsample_ARI']>=.3]
        if not valid:
            valid=[r for r in metrics if r['algorithm']==algo and r['silhouette_dev'] is not None]
        preferred=max(valid,key=lambda r:(r['silhouette_dev'],r['stability_subsample_ARI']))
        selected[algo]=preferred
    metadata={'version':'clustering_v1','source_docente':str(source),'sha256_docente':sha(source),'sha256_documents':sha(ROOT/'datos/procesados/documents.tsv'),'sha256_script':sha(Path(__file__)),'seed':42,'test_evaluated':False,'trials':len(metrics),'assignment_rows':len(assignments),'preferred_exploratory':selected,'singleton_exceptions':[{'experiment_id':g['experiment_id'],'cluster_id':g['cluster_id']} for g in profiles if g['size']==1],'selection_rule':'Revisión exploratoria posterior a los ensayos, no pre-registrada ni selección final: silhouette dev mayor entre candidatos con min train>=5, fracción máxima train<=.6 y estabilidad de submuestreo ARI>=.3. Un grupo sin asignaciones dev no se elimina artificialmente: dev contiene obras distintas. Comprobar mezcla de obras/personajes antes de paso 7. No comparar directamente silhouette entre espacios o distancias diferentes.','stability':'ARI entre agrupamiento completo y submuestras train del 80% con semillas 11,22,33, manteniendo representación fija; KMeans además semillas 7,21 en train completo. No es robustez del pipeline completo.','versions':{n:importlib.metadata.version(n) for n in ('scikit-learn','numpy','scipy','joblib')},'validations':{'no_test_assignments':all(r['split']!='test' for r in assignments),'all_experiments_255_assignments':all(sum(r['experiment_id']==t['id'] for r in assignments)==255 for t in trials),'representatives_all_available_up_to_three':all(sum(p['experiment_id']==g['experiment_id'] and p['cluster_id']==g['cluster_id'] for p in passages)==min(3,g['size']) for g in profiles),'preferred_minimum_two_representatives':all(g['size']>=2 for g in profiles if g['experiment_id'] in {r['experiment_id'] for r in selected.values()}),'ten_words_per_cluster':all(sum(w['experiment_id']==g['experiment_id'] and w['cluster_id']==g['cluster_id'] for w in words)==10 for g in profiles)}}
    assert all(metadata['validations'].values())
    (OUT/'summary.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'trials':len(metrics),'preferred':{a:r['experiment_id'] for a,r in selected.items()},'validation':metadata['validations']},indent=2),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
