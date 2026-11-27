"""Paso 6: LDA y NMF en Pipelines derivados del ejemplo docente."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
import time
import warnings
import joblib
import numpy as np
from scipy import sparse
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from representaciones import crear_pipeline

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'resultados/temas'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f,delimiter='\t'))
def write(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)

def plan():
    trials=[]
    def add(stage,algo='LDA',norm='N2',threshold='docente',k=4,max_iter=None,learning_method='batch',doc_prior=None,word_prior=None,init='nndsvda',alpha_W=0.,alpha_H=0.,l1_ratio=0.,grams=(1,1)):
        t=dict(stage=stage,algo=algo,norm=norm,threshold=threshold,k=k,max_iter=max_iter or (30 if algo=='LDA' else 200),learning_method=learning_method,doc_prior=doc_prior,word_prior=word_prior,init=init,alpha_W=alpha_W,alpha_H=alpha_H,l1_ratio=l1_ratio,grams=list(grams))
        key={a:b for a,b in t.items() if a!='stage'}
        if not any({a:b for a,b in old.items() if a not in ('stage','id')}==key for old in trials):
            t['id']=f'T{len(trials)+1:03d}';trials.append(t)
    for norm in ('N0','N1','N2'):
        for algo in ('LDA','NMF'):
            add('normalizacion',norm=norm,algo=algo)
    for threshold in ('filtrado','amplio'):
        for algo in ('LDA','NMF'):
            add('umbrales',threshold=threshold,algo=algo)
    for algo in ('LDA','NMF'):
        add('ngramas',grams=(1,2),algo=algo)
    for k in (2,6,8):
        for algo in ('LDA','NMF'):
            add('numero_temas',k=k,algo=algo)
    for iterations in (15,50):
        add('iteraciones',max_iter=iterations)
    for iterations in (100,400):
        add('iteraciones',max_iter=iterations,algo='NMF')
    add('learning_method',learning_method='online')
    add('priors',doc_prior=.1)
    add('priors',word_prior=.01)
    add('priors',doc_prior=.1,word_prior=.01)
    add('init',algo='NMF',init='nndsvd')
    add('init',algo='NMF',init='random')
    add('regularizacion',algo='NMF',alpha_W=.0001)
    add('regularizacion',algo='NMF',alpha_H=.01)
    add('regularizacion',algo='NMF',alpha_W=.0001,alpha_H=.01,l1_ratio=.5)
    add('revision_regularizacion',algo='NMF',alpha_W=.000001,alpha_H=.00001,l1_ratio=.5)
    return trials

def reconstruction(X,W,H):
    # Norma Frobenius sin densificar el documento-vocabulario completo.
    squared=float(X.multiply(X).sum())-2*float(np.sum((X@H.T)*W))+float(np.sum((W.T@W)*(H@H.T)))
    return float(np.sqrt(max(squared,0.)))

def main():
    OUT.mkdir(exist_ok=True);models=ROOT/'modelos/temas';models.mkdir(exist_ok=True)
    ref=ROOT/'referencias/docente';ref.mkdir(exist_ok=True)
    source=ref / 'lda_pipeline.py'
    dest=ref/source.name
    if dest.exists() and sha(dest)!=sha(source):
        raise ValueError('Referencia docente diferente')
    if not dest.exists():dest.write_bytes(source.read_bytes())
    docs=read(ROOT/'datos/procesados/documents.tsv')
    split=json.loads((ROOT/'documentacion/reporte_particiones.json').read_text(encoding='utf-8'))
    assert sha(ROOT/'datos/procesados/documents.tsv')==split['sha256_documents']
    parts={s:[r for r in docs if r['split']==s] for s in ('train','dev')}
    prepconfig=json.loads((ROOT/'config/preprocesamiento.json').read_text(encoding='utf-8'))
    inputs={}
    for norm in ('N0','N1','N2'):
        p=ROOT/f'datos/procesados/preprocesamiento/{norm}.tsv'
        assert sha(p)==prepconfig['resultados'][norm]['sha256']
        rows=read(p)
        assert [(r['fragment_id'],r['split']) for r in rows]==[(r['fragment_id'],r['split']) for r in docs]
        inputs[norm]={s:[r['tokens_json'] for r in rows if r['split']==s] for s in ('train','dev')}
    trials=plan()
    (ROOT/'config/temas_plan.json').write_text(json.dumps({'version':'temas_v1','seed':42,'max_features':5000,'thresholds':{'docente':[3,.85],'filtrado':[2,.95],'amplio':[1,1.]},'rationale':'Plan acotado de un factor respecto a N2/unigramas/4 temas. Umbrales y límite de 5000 características tomados del ejemplo docente; sin SVD. No se selecciona por test.','test':'reservado, sin transformaciones ni evaluación en paso 6','trials':trials},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    experiments=[];topicwords=[];representatives=[];weights=[];profiles=[];coherence_rows=[]
    vocab_groups={};failed=[]
    for t in trials:
        start=time.perf_counter();eid=t['id'];print(eid,t['algo'],t['stage'],flush=True)
        mindf,maxdf={'docente':(3,.85),'filtrado':(2,.95),'amplio':(1,1.)}[t['threshold']]
        representation=crear_pipeline('frecuencia' if t['algo']=='LDA' else 'tfidf',t['grams'],mindf,maxdf)
        representation.set_params(conteos__max_features=5000)
        if t['algo']=='LDA':
            estimator=LatentDirichletAllocation(n_components=t['k'],max_iter=t['max_iter'],learning_method=t['learning_method'],doc_topic_prior=t['doc_prior'],topic_word_prior=t['word_prior'],random_state=42,n_jobs=1,evaluate_every=-1)
        else:
            estimator=NMF(n_components=t['k'],max_iter=t['max_iter'],init=t['init'],alpha_W=t['alpha_W'],alpha_H=t['alpha_H'],l1_ratio=t['l1_ratio'],random_state=42)
        pipe=Pipeline(list(representation.steps)+[('topic_modeling',estimator)])
        values=inputs[t['norm']]
        with warnings.catch_warnings(record=True) as logged:
            warnings.simplefilter('always')
            pipe.fit(values['train'])
            train=pipe[:-1].transform(values['train']);dev=pipe[:-1].transform(values['dev'])
            if t['algo']=='NMF' and not np.any(estimator.components_>0):
                # Un ensayo degenerado se registra; no inventar pesos ni temas.
                error='Regularización colapsa todas las componentes a cero; transform no es válido.'
                bad={key:'' for key in experiments[0]}
                bad.update(experiment_id=eid,algorithm=t['algo'],stage=t['stage'],normalizacion=t['norm'],ngram_range=str(t['grams']),threshold=t['threshold'],min_df=mindf,max_df=maxdf,max_features=5000,features=estimator.components_.shape[1],n_components=t['k'],max_iter=t['max_iter'],init=t['init'],alpha_W=t['alpha_W'],alpha_H=t['alpha_H'],l1_ratio=t['l1_ratio'],zero_components=t['k'],n_iter_real=int(estimator.n_iter_),warnings=error,status='failed_zero_components',seconds=round(time.perf_counter()-start,3))
                experiments.append(bad);failed.append({'experiment_id':eid,'reason':error})
                write(OUT/'experiments.tsv',experiments)
                continue
            W=estimator.transform(train);D=estimator.transform(dev)
        H=estimator.components_;terms=pipe.named_steps['conteos'].get_feature_names_out()
        vocabhash=hashlib.sha256(json.dumps(terms.tolist(),ensure_ascii=False).encode('utf-8')).hexdigest()
        group=t['norm']+'_'+vocabhash[:12]
        # Comparabilidad de perplejidad: mismo vocabulario, representación e IDs dev.
        vocab_groups.setdefault(group,[]).append(eid)
        frozen_vocab=dict(pipe.named_steps['conteos'].vocabulary_)
        assert len(terms)<=5000 and np.isfinite(W).all() and np.isfinite(D).all() and np.isfinite(H).all()
        assert (W>=0).all() and (D>=0).all() and (H>=0).all()
        zerotrain=np.diff(train.indptr)==0;zerodev=np.diff(dev.indptr)==0
        assert not zerotrain.any() and not zerodev.any(), 'Registrar y excluir ceros antes de métricas.'
        if t['algo']=='LDA':
            assert np.allclose(W.sum(axis=1),1) and np.allclose(D.sum(axis=1),1)
            trainmetric=float(estimator.perplexity(train));devmetric=float(estimator.perplexity(dev))
            metric='perplexity'
        else:
            trainmetric=reconstruction(train,W,H);devmetric=reconstruction(dev,D,H);metric='frobenius_reconstruction_error'
        components=[set(np.argsort(-h,kind='stable')[:10]) for h in H]
        overlaps=[len(a&b)/len(a|b) for a,b in combinations(components,2)]
        normalized_W=np.divide(W,W.sum(axis=1,keepdims=True),out=np.zeros_like(W),where=W.sum(axis=1,keepdims=True)>0)
        normalized_D=np.divide(D,D.sum(axis=1,keepdims=True),out=np.zeros_like(D),where=D.sum(axis=1,keepdims=True)>0)
        # Coocurrencia documental de entrenamiento (conteos, incluso para NMF).
        count_end=list(pipe.named_steps).index('conteos')+1
        counts=pipe[:count_end].transform(values['train']).tocsr()
        binary=counts.copy();binary.data[:]=1
        dfs=np.asarray(binary.sum(axis=0)).ravel()
        coherences=[]
        for topic,h in enumerate(H):
            top=np.argsort(-h,kind='stable')[:10]
            topicwords.extend({'experiment_id':eid,'algorithm':t['algo'],'topic_id':topic,'rank':rank,'word':terms[j],'weight':float(h[j])} for rank,j in enumerate(top,1))
            pairvalues=[]
            for m in range(1,10):
                for l in range(m):
                    co=float(binary[:,top[m]].multiply(binary[:,top[l]]).sum())
                    pairvalues.append(float(np.log((co+1)/dfs[top[l]])))
            coherence=float(np.mean(pairvalues));coherences.append(coherence)
            coherence_rows.append({'experiment_id':eid,'algorithm':t['algo'],'topic_id':topic,'umass_train':coherence,'definition':'mean log((D(w_m,w_l)+1)/D(w_l)) over top10 ranked pairs; document cooccurrence train'})
            # Ordenar por peso crudo dentro de cada tema, nunca comparar escalas
            # entre temas NMF. Las versiones normalizadas son solo visualización.
            ranked=np.argsort(-W[:,topic],kind='stable')[:3]
            for rank,i in enumerate(ranked,1):
                r=parts['train'][i]
                representatives.append({'experiment_id':eid,'algorithm':t['algo'],'topic_id':topic,'rank':rank,'fragment_id':r['fragment_id'],'book_id':r['book_id'],'title':r['title'],'author':r['author'],'raw_topic_weight':float(W[i,topic]),'row_normalized_weight':float(normalized_W[i,topic]),'text':r['text']})
            topidx=np.argsort(-W[:,topic],kind='stable')[:10]
            books=Counter(parts['train'][i]['book_id'] for i in topidx);authors=Counter(parts['train'][i]['author'] for i in topidx)
            book,nbook=books.most_common(1)[0];author,nauthor=authors.most_common(1)[0]
            profiles.append({'experiment_id':eid,'algorithm':t['algo'],'topic_id':topic,'dominant_train_documents':int(np.sum(W.argmax(axis=1)==topic)),'dominant_dev_documents':int(np.sum(D.argmax(axis=1)==topic)),'top10_book':book,'top10_book_fraction':nbook/10,'top10_author':author,'top10_author_fraction':nauthor/10,'umass_train':coherence,'zero_component':int(not np.any(h>0))})
        for s,mat,norm in [('train',W,normalized_W),('dev',D,normalized_D)]:
            for i,r in enumerate(parts[s]):
                for topic in range(t['k']):
                    weights.append({'fragment_id':r['fragment_id'],'split':s,'algorithm':t['algo'],'experiment_id':eid,'topic_id':topic,'topic_weight':float(mat[i,topic]),'row_normalized_weight':float(norm[i,topic]),'weight_kind':'probability_LDA' if t['algo']=='LDA' else 'nonnegative_factor_NMF'})
        # Guardar factores crudos, IDs y componente-vocabulario completos.
        expdir=OUT/eid;expdir.mkdir(exist_ok=True)
        np.savez_compressed(expdir/'factors.npz',train=W,dev=D,components=H)
        (expdir/'features.json').write_text(json.dumps(terms.tolist(),ensure_ascii=False),encoding='utf-8')
        write(expdir/'document_ids.tsv',[{'fragment_id':r['fragment_id'],'split':s,'row_index':i} for s in ('train','dev') for i,r in enumerate(parts[s])])
        joblib.dump(pipe,models/f'{eid}.joblib')
        loaded=joblib.load(models/f'{eid}.joblib')
        # NMF resuelve una optimización cuya tolerancia depende del lote:
        # comparar el mismo lote completo, no un subconjunto con otro criterio.
        assert np.allclose(loaded.transform(values['dev']),D)
        assert frozen_vocab==pipe.named_steps['conteos'].vocabulary_
        experiments.append({'experiment_id':eid,'algorithm':t['algo'],'stage':t['stage'],'normalizacion':t['norm'],'ngram_range':str(t['grams']),'threshold':t['threshold'],'min_df':mindf,'max_df':maxdf,'max_features':5000,'features':len(terms),'n_components':t['k'],'max_iter':t['max_iter'],'learning_method':t['learning_method'] if t['algo']=='LDA' else '', 'doc_topic_prior':estimator.doc_topic_prior_ if t['algo']=='LDA' else '', 'topic_word_prior':estimator.topic_word_prior_ if t['algo']=='LDA' else '', 'init':t['init'] if t['algo']=='NMF' else '', 'alpha_W':t['alpha_W'] if t['algo']=='NMF' else '', 'alpha_H':t['alpha_H'] if t['algo']=='NMF' else '', 'l1_ratio':t['l1_ratio'] if t['algo']=='NMF' else '', 'metric':metric,'train_metric':trainmetric,'dev_metric':devmetric,'comparison_group':group,'mean_umass_train':float(np.mean(coherences)),'mean_top10_jaccard':float(np.mean(overlaps)),'max_top10_jaccard':float(max(overlaps)),'zero_components':int(sum(not np.any(h>0) for h in H)),'zero_train_documents':int(zerotrain.sum()),'zero_dev_documents':int(zerodev.sum()),'zero_train_topic_weights':int(np.sum(W.sum(axis=1)==0)),'zero_dev_topic_weights':int(np.sum(D.sum(axis=1)==0)),'n_iter_real':int(estimator.n_iter_),'warnings':'; '.join(str(w.message) for w in logged),'seconds':round(time.perf_counter()-start,3),'status':'ok'})
        write(OUT/'experiments.tsv',experiments)
    write(OUT/'topic_results.tsv',weights)
    write(OUT/'topic_words.tsv',topicwords)
    write(OUT/'representative_passages.tsv',representatives)
    write(OUT/'topic_profiles.tsv',profiles)
    write(OUT/'coherence.tsv',coherence_rows)
    write(ROOT/'resultados/experimentos/temas.tsv',experiments)
    # Selección de ejemplos dev determinista, antes de inspección de temas:
    # primer fragmento por libro, ordenando IDs; cinco obras = cinco ejemplos.
    selected=[];seen=set()
    for r in sorted(parts['dev'],key=lambda r:r['fragment_id']):
        if r['book_id'] not in seen:
            selected.append(r['fragment_id']);seen.add(r['book_id'])
    write(OUT/'dev_example_weights.tsv',[r for r in weights if r['split']=='dev' and r['fragment_id'] in selected])
    base=json.loads((ROOT/'documentacion/manifiesto_base.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/e['destino'])==e['sha256'] for e in base['archivos'])
    manifest=json.loads((ROOT/'config/representaciones.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/p)==v for p,v in manifest['archivos'].items())
    report={'version':'temas_v1','trials':len(trials),'seed':42,'sha256_script':sha(Path(__file__)),'sha256_documents':sha(ROOT/'datos/procesados/documents.tsv'),'source_docente':str(source),'sha256_docente':sha(source),'test_evaluated':False,'dev_examples':selected,'perplexity_comparison_groups':vocab_groups,'coherence_definition':'UMass promedio de 45 pares de top10 por tema: log((coocurrencias documentales train+1)/frecuencia documental train de palabra previa). No se comparan valores como prueba de semántica entre vocabularios diferentes.','redundancy':'Jaccard entre conjuntos de 10 palabras por tema, media y máximo de todos los pares.','NMF_weights':'topic_weight conserva factores no negativos. row_normalized_weight divide cada fila por su suma; visualización relativa, no probabilidad calibrada.','selection':'Sin selección final; interpretar candidatos antes de paso 7. No comparar perplejidad con error Frobenius; comparar errores solo con misma representación, corpus y escala.','versions':{n:importlib.metadata.version(n) for n in ('scikit-learn','numpy','scipy','joblib')},'validations':{'no_test_rows':all(r['split']!='test' for r in weights),'ten_words_per_topic':all(sum(w['experiment_id']==p['experiment_id'] and w['topic_id']==p['topic_id'] for w in topicwords)==10 for p in profiles),'three_unique_representatives':all(len({r['fragment_id'] for r in representatives if r['experiment_id']==p['experiment_id'] and r['topic_id']==p['topic_id']})==3 for p in profiles),'model_reload_checked':True,'base_and_step4_intact':True,'nonnegative_finite_factors':True,'LDA_row_sums_one':True}}
    report['failed_trials']=failed
    report['successful_trials']=len(trials)-len(failed)
    report['exploratory_extension']='T032 reduce regularización después de observar colapso de T031 en train; solo usa evidencia train/dev.'
    assert all(report['validations'].values())
    (OUT/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'trials':len(trials),'topic_weight_rows':len(weights),'validations':report['validations']},indent=2),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
