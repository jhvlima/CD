"""Experimento de pesquisa; blocos separados de dados, seleção, avaliação e explicação."""
from pathlib import Path
import json,hashlib,platform,os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib,sklearn
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier,export_text,plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score,accuracy_score,classification_report,confusion_matrix,make_scorer
from threadpoolctl import threadpool_limits

B=Path(__file__).resolve().parents[1]
DADOS=B/'dados';RES=B/'resultados';FIG=B/'figuras';META=B/'metadados'
for _d in [DADOS,RES,FIG,META]:_d.mkdir(exist_ok=True)
SEED=51
COUNTS=['goals','assists','yellowCards','redCards','tackles','fouls','interceptions','saves','goalsConceded']
FEATURES=[x+'_90' for x in COUNTS]
NAMES=['Gols','Assistências','Amarelos','Vermelhos','Desarmes','Faltas cometidas','Interceptações','Defesas','Gols sofridos']
LABELS=['D','M','F','G'];LABEL_NAMES=['Defesa','Meio','Ataque','Goleiro']
scorer=make_scorer(f1_score,labels=LABELS,average='macro',zero_division=0)
score_line=make_scorer(f1_score,labels=['D','M','F'],average='macro',zero_division=0)

def logistic():return LogisticRegression(C=1,max_iter=3000,random_state=SEED)
def selector(k):return Pipeline([('escala',StandardScaler()),('rfe',RFE(logistic(),n_features_to_select=k,step=1))])

# 1. Dados: uma observação por jogador e edição, quatro classes.
raw=pd.read_csv(DADOS/'sofascore_coleta.csv');frames=[];coverage=[];gaps=[];exclusions=[]
for (league,season),g in raw.groupby(['liga','temporada']):
    needed=['minutesPlayed']+COUNTS
    for c in needed:gaps.append(dict(liga=league,temporada=season,campo=c,vazios=int(g[c].isna().sum()),linhas=len(g)))
    repeated=set(g[g.duplicated('player_id',keep=False)].player_id)
    mask=g.minutesPlayed.ge(900)&g[needed].notna().all(axis=1)&g.posicao.isin(LABELS)&~g.player_id.isin(repeated)
    q=g[mask].copy();assert q.player_id.is_unique
    assert (q[needed]>=0).all().all()
    for c in COUNTS:q[c+'_90']=90*q[c]/q.minutesPlayed
    frames.append(q)
    rej=g[~mask].copy();rej['motivo']=np.select([rej.player_id.isin(repeated),rej.minutesPlayed.lt(900)],['ID ambiguo/repetido','menos de 900 minutos'],default='campo obrigatorio ausente ou posicao invalida');exclusions.append(rej)
    coverage.append(dict(liga=league,temporada=season,brutos=len(g),elegiveis=len(q),clubes=q.team_id.nunique(),classes=q.posicao.value_counts().to_dict()))
d=pd.concat(frames,ignore_index=True);d.to_csv(DADOS/'dados_elegiveis.csv',index=False);pd.DataFrame(coverage).to_csv(DADOS/'cobertura.csv',index=False);pd.DataFrame(gaps).to_csv(DADOS/'lacunas.csv',index=False);pd.concat(exclusions).to_csv(DADOS/'exclusoes.csv',index=False)
br=d[(d.liga=='BR')&(d.temporada=='2024')]
train,holdout=train_test_split(br,test_size=.25,stratify=br.posicao,random_state=SEED)
assert not set(train.player_id)&set(holdout.player_id)
train[FEATURES].corr().to_csv(DADOS/'correlacoes_treino.csv')
assert not train[FEATURES].nunique().le(1).any()

# 2. Feature Selection: scaler e RFE dentro de cada fold, sem holdout ou outras ligas.
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
cvrows=[]
with threadpool_limits(limits=min(16,os.cpu_count() or 1)):
    for k in range(3,len(FEATURES)+1):
        model=selector(k)
        scores=cross_val_score(model,train[FEATURES],train.posicao,cv=cv,scoring=scorer,n_jobs=1)
        cvrows.append(dict(k=k,media=float(scores.mean()),desvio=float(scores.std(ddof=1)),erro_padrao=float(scores.std(ddof=1)/np.sqrt(len(scores))),folds=scores.tolist()))
        print('CV RFE',k,round(scores.mean(),4),flush=True)
    best=max(cvrows,key=lambda x:x['media']);threshold=best['media']-best['erro_padrao']
    chosen=min(x['k'] for x in cvrows if x['media']>=threshold)
    rfe=selector(chosen).fit(train[FEATURES],train.posicao)
    selected=[str(f) for f in np.array(FEATURES)[rfe.named_steps['rfe'].support_]]
    pd.DataFrame(cvrows).to_csv(RES/'selecao_cv.csv',index=False)
    pd.DataFrame(dict(atributo=FEATURES,selecionado=rfe.named_steps['rfe'].support_,ranking=rfe.named_steps['rfe'].ranking_)).to_csv(RES/'atributos_selecionados.csv',index=False)
    stability=[]
    for fold,(a,v) in enumerate(cv.split(train,train.posicao)):
        fold_selector=selector(chosen).fit(train.iloc[a][FEATURES],train.iloc[a].posicao)
        for name,supported in zip(FEATURES,fold_selector.named_steps['rfe'].support_):stability.append(dict(fold=fold,atributo=name,selecionado=bool(supported)))
    pd.DataFrame(stability).groupby('atributo').selecionado.mean().rename('frequencia_5folds').to_csv(RES/'estabilidade_selecao.csv')
    print('SELECIONADOS',chosen,selected,flush=True)
    # Mesmos modelos treinados em BR2024 são usados em todos os testes; sem refit.
    datasets={'holdout_BR2024':holdout}
    discarded=[]
    for league,season in [('BR','2025'),('PL','2023-24'),('PL','2024-25')]:
        candidate=d[(d.liga==league)&(d.temporada==season)]
        q=candidate[~candidate.player_id.isin(train.player_id)]
        datasets[f'{league}{season}_novos']=q
        discarded.append(dict(liga=league,temporada=season,elegiveis=len(candidate),excluidos_por_id_treino=len(candidate)-len(q),teste=len(q)))
    pd.DataFrame(discarded).to_csv(DADOS/'sobreposicoes_externas.csv',index=False)
    splits={'treino':train.player_id.astype(int).tolist(),'holdout':holdout.player_id.astype(int).tolist(),'testes':{name:frame.player_id.astype(int).tolist() for name,frame in datasets.items()},'cv':[{'fold':i,'treino':train.iloc[a].player_id.astype(int).tolist(),'validacao':train.iloc[v].player_id.astype(int).tolist()} for i,(a,v) in enumerate(cv.split(train,train.posicao))]}
    (META/'splits.json').write_text(json.dumps(splits,indent=2))
    for frame in datasets.values():assert not set(train.player_id)&set(frame.player_id)
    bundles={};metrics=[];reports={};predictions=[];coefs=[]
    for variant,features in [('completo',FEATURES),('selecionado',selected)]:
        models={'Logistica':Pipeline([('escala',StandardScaler()),('modelo',logistic())]),'Arvore':DecisionTreeClassifier(max_depth=3,min_samples_leaf=8,random_state=SEED),'RandomForest':RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=3,random_state=SEED,n_jobs=-1)}
        if variant=='completo':models['Dummy']=DummyClassifier(strategy='most_frequent')
        for modelname,model in models.items():
            model.fit(train[features],train.posicao)
            bundles[variant+'_'+modelname]=dict(model=model,features=features)
            if modelname=='Logistica':
                for label,weights in zip(model.named_steps['modelo'].classes_,model.named_steps['modelo'].coef_):
                    coefs.extend(dict(conjunto=variant,classe=label,atributo=f,coeficiente=float(w)) for f,w in zip(features,weights))
            if modelname=='Arvore':
                (RES/f'regras_arvore_{variant}.txt').write_text(export_text(model,feature_names=features,decimals=3))
                fig,ax=plt.subplots(figsize=(22,10));plot_tree(model,feature_names=[NAMES[FEATURES.index(f)]+' /90' for f in features],class_names=[LABEL_NAMES[LABELS.index(c)] for c in model.classes_],filled=True,rounded=True,fontsize=9,ax=ax);fig.suptitle('Árvore de decisão — '+variant+' — treino BR2024');fig.savefig(FIG/f'arvore_{variant}.png',dpi=140,bbox_inches='tight');plt.close(fig)
            for name,test in datasets.items():
                pred=model.predict(test[features]);line=test.posicao.ne('G').to_numpy()
                metrics.append(dict(teste=name,conjunto=variant,modelo=modelname,n_atributos=len(features),n_treino=len(train),n_teste=len(test),n_linha=int(line.sum()),f1_macro=f1_score(test.posicao,pred,labels=LABELS,average='macro',zero_division=0),acuracia=accuracy_score(test.posicao,pred),f1_macro_linha=f1_score(test.posicao.to_numpy()[line],pred[line],labels=['D','M','F'],average='macro',zero_division=0)))
                reports[name+'_'+variant+'_'+modelname]=dict(por_classe=classification_report(test.posicao,pred,labels=LABELS,output_dict=True,zero_division=0),matriz=confusion_matrix(test.posicao,pred,labels=LABELS).tolist(),ordem=LABELS)
                predictions.extend(dict(teste=name,conjunto=variant,modelo=modelname,player_id=int(row.player_id),nome=row.nome,real=row.posicao,previsto=p) for row,p in zip(test.itertuples(),pred))
            print('AVALIADO',variant,modelname,flush=True)
    pd.DataFrame(metrics).to_csv(RES/'metricas.csv',index=False);pd.DataFrame(predictions).to_csv(RES/'predicoes.csv',index=False);pd.DataFrame(coefs).to_csv(RES/'coeficientes_logistica.csv',index=False);(RES/'metricas_classes.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
    # 3. Feature Importance pós-hoc: não realimenta seleção ou ajuste.
    importance=[]
    for modelname in ['Logistica','Arvore','RandomForest']:
        model=bundles['completo_'+modelname]['model']
        if modelname=='RandomForest':model.set_params(n_jobs=1)
        for name in ['holdout_BR2024','BR2025_novos','PL2024-25_novos']:
            frame=datasets[name]
            for subset,part,scoring in [('quatro_classes',frame,scorer),('jogadores_linha',frame[frame.posicao.ne('G')],score_line)]:
                result=permutation_importance(model,part[FEATURES],part.posicao,scoring=scoring,n_repeats=20,random_state=SEED,n_jobs=1)
                for i,f in enumerate(FEATURES):importance.append(dict(modelo=modelname,teste=name,recorte=subset,atributo=f,media=float(result.importances_mean[i]),desvio_permutacoes=float(result.importances_std[i]),repeticoes=20))
            print('IMPORTANCIA',modelname,name,flush=True)
    pd.DataFrame(importance).to_csv(RES/'importancias_permutacao.csv',index=False)

# 4. Artefatos, gráficos e verificações da execução.
joblib.dump(bundles,RES/'modelos.joblib')
loaded=joblib.load(RES/'modelos.joblib')
for name,bundle in loaded.items():
    original=bundles[name];features=bundle['features']
    assert np.array_equal(bundle['model'].predict(holdout[features].head()),original['model'].predict(holdout[features].head()))
m=pd.DataFrame(metrics);assert np.isfinite(m[['f1_macro','acuracia','f1_macro_linha']]).all().all()
assert len(predictions)==m.n_teste.sum()
fig,ax=plt.subplots(figsize=(8,4));t=pd.DataFrame(cvrows);ax.errorbar(t.k,t.media,yerr=t.erro_padrao,marker='o',capsize=4);ax.axhline(threshold,ls='--',color='gray',label='Melhor média − 1 erro-padrão');ax.axvline(chosen,color='orange',ls=':',label=f'Escolhidos {chosen} atributos');ax.set(xlabel='Quantidade de atributos',ylabel='F1 macro médio na validação',title='Feature Selection — apenas treino BR2024');ax.legend();fig.tight_layout();fig.savefig(FIG/'selecao_cv.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(10,5));coef=pd.DataFrame(coefs);mat=coef[coef.conjunto=='completo'].pivot(index='classe',columns='atributo',values='coeficiente').reindex(index=LABELS,columns=FEATURES);limit=abs(mat.to_numpy()).max();im=ax.imshow(mat,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto');ax.set_xticks(range(len(FEATURES)),NAMES,rotation=35,ha='right');ax.set_yticks(range(4),LABEL_NAMES);ax.set_title('Coeficientes padronizados — regressão logística completa');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(FIG/'coeficientes.png',dpi=160);plt.close(fig)
for subset in ['quatro_classes','jogadores_linha']:
    t=pd.DataFrame(importance);t=t[(t.modelo=='RandomForest')&(t.recorte==subset)];mat=t.pivot(index='atributo',columns='teste',values='media').reindex(FEATURES)
    ax=mat.plot.barh(figsize=(10,6));ax.set_yticklabels(NAMES);ax.set_xlabel('Queda de F1 macro ao permutar o atributo');ax.set_title('Feature Importance — Random Forest — '+subset.replace('_',' '));plt.tight_layout();plt.savefig(FIG/f'importancia_RF_{subset}.png',dpi=150);plt.close()
t=m.copy();t['modelo_conjunto']=t.modelo+' · '+t.conjunto;ax=t.pivot(index='teste',columns='modelo_conjunto',values='f1_macro').plot.barh(figsize=(12,6),xlim=(0,1));ax.set_xlabel('F1 macro — quatro classes');ax.set_ylabel('');ax.set_title('Treino fixo: 75% do Brasileirão 2024');ax.legend(bbox_to_anchor=(1,1));plt.tight_layout();plt.savefig(FIG/'comparacao_modelos.png',dpi=150);plt.close()
manifest=dict(data='2026-12-01',python=platform.python_version(),sklearn=sklearn.__version__,seed=SEED,treino=len(train),holdout=len(holdout),modelo_nao_viu_linhas_teste=True,intersecao_ids_treino_testes=0,features=FEATURES,selecionados=selected,k=chosen,criterio='menor k dentro de 1 erro-padrao do melhor CV',validacao_folds=5,limiar_cv=threshold,hash_dataset=hashlib.sha256((DADOS/'dados_elegiveis.csv').read_bytes()).hexdigest(),modelo='resultados/modelos.joblib',refit_operacional=False,avaliacao_exploratoria=True,smoke_test_modelos_recarregados='passou',quantidade_avaliacoes=len(metrics))
(META/'manifest_experimento.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print('CONCLUIDO',len(metrics),'avaliacoes; atributos',selected,flush=True)
