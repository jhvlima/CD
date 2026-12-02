"""Piloto com configuracoes fixas; nao e o notebook de entrega da disciplina."""
from pathlib import Path
import json, hashlib, platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.base import clone
from threadpoolctl import threadpool_limits
import sklearn

OUT=Path(__file__).resolve().parents[1]
RAW=OUT/'raw'
DADOS=OUT/'dados'; RES=OUT/'resultados'; FIG=OUT/'figuras'; META=OUT/'metadados'
for _d in [DADOS,RES,FIG,META]:_d.mkdir(exist_ok=True)
SEED=51
EVENTS=['goals','assists','yellowCards','redCards','tackles','fouls']
RATES=[f'{c}_90' for c in EVENTS]
MODELS={'Dummy':DummyClassifier(strategy='most_frequent'),'Logistica':make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,random_state=SEED)),'RandomForest':RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=3,random_state=SEED,n_jobs=-1)}
LABELS=['D','M','F']
raw=pd.read_csv(DADOS/'sofascore_coleta.csv'); audit=[];clean=[];excluded=[];missing=[]
for (league,season),g in raw.groupby(['liga','temporada']):
    needed=['posicao','minutesPlayed']+EVENTS
    for c in needed+['appearances','matchesStarted']:
        missing.append(dict(liga=league,temporada=season,campo=c,linhas=len(g),vazios=int(g[c].isna().sum())))
    conflicts=g.groupby('player_id').posicao.nunique();ambiguous=set(conflicts[conflicts>1].index)
    duplicates=set(g[g.duplicated('player_id',keep=False)].player_id)
    mask=g.posicao.isin(LABELS)&g.minutesPlayed.ge(900)&g[needed].notna().all(axis=1)&~g.player_id.isin(ambiguous|duplicates)
    q=g[mask].copy();q['fonte']='SofaScore'
    assert q.player_id.is_unique
    assert (q[['minutesPlayed']+EVENTS]>=0).all().all()
    for c in EVENTS:q[c+'_90']=90*q[c]/q.minutesPlayed
    clean.append(q)
    audit.append(dict(fonte='SofaScore',liga=league,temporada=season,linhas_coletadas=len(g),ids=g.player_id.nunique(),ids_conflitantes=len(ambiguous),ids_repetidos=len(duplicates),goleiros=int(g.posicao.eq('G').sum()),abaixo_900=int((g.posicao.isin(LABELS)&g.minutesPlayed.lt(900)).sum()),vazios_atributos=int(g[['minutesPlayed']+EVENTS].isna().sum().sum()),elegiveis=len(q),clubes=q.team_id.nunique(),menor_elenco_elegivel=int(q.groupby('team_id').size().min()),classes=q.posicao.value_counts().to_dict()))
    rej=g[~mask].copy();rej['motivo']=np.select([rej.posicao.eq('G'),rej.player_id.isin(ambiguous|duplicates),rej.minutesPlayed.lt(900)],['goleiro','id repetido/conflito','menos de 900 minutos'],default='campo obrigatorio ausente');excluded.append(rej)
sofa=pd.concat(clean,ignore_index=True);sofa.to_csv(DADOS/'sofascore_elegiveis.csv',index=False);pd.concat(excluded).to_csv(DADOS/'sofascore_exclusoes.csv',index=False);pd.DataFrame(missing).to_csv(DADOS/'lacunas_sofascore.csv',index=False)

cart=[]
for year in [2024,2025]:
    g=pd.read_csv(RAW/f'cartola_{year}_rodada38.csv');q=g[g['atletas.posicao_id'].isin([2,3,4,5]) & g['atletas.jogos_num'].ge(10)].copy()
    q=q.sort_values(['atletas.clube_id','atletas.jogos_num','atletas.atleta_id'],ascending=[True,False,True]).groupby('atletas.clube_id').head(14)
    assert q['atletas.atleta_id'].is_unique
    t=pd.DataFrame({'player_id':q['atletas.atleta_id'],'nome':q['atletas.apelido'],'team_id':q['atletas.clube_id'],'clube':q['atletas.clube.id.full.name'],'posicao':q['atletas.posicao_id'].map({2:'D',3:'D',4:'M',5:'F'}),'appearances':q['atletas.jogos_num']})
    for src,dst in zip(['G','A','CA','CV','DS','FC'],EVENTS):t[dst]=q[src].fillna(0);t[dst+'_jogo']=t[dst]/t.appearances
    t['temporada']=str(year);t['liga']='BR';t['fonte']='Cartola';cart.append(t)
    audit.append(dict(fonte='Cartola',liga='BR',temporada=str(year),linhas_coletadas=len(g),ids=g['atletas.atleta_id'].nunique(),elegiveis=len(t),clubes=t.team_id.nunique(),menor_elenco_elegivel=int(t.groupby('team_id').size().min()),celulas_eventos_esparsos_vazias=int(q[['G','A','CA','CV','DS','FC']].isna().sum().sum()),classes=t.posicao.value_counts().to_dict()))
cart=pd.concat(cart,ignore_index=True);cart.to_csv(DADOS/'cartola_elegiveis.csv',index=False)
(DADOS/'cobertura.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2));pd.DataFrame(audit).to_csv(DADOS/'cobertura.csv',index=False)

metrics=[];predictions=[];reports={};splits=[]
def experiment(name,train,test,features,source,kind):
    overlap=set(train.player_id)&set(test.player_id)
    assert not overlap,(name,'vazamento',overlap)
    assert len(train) and len(test)
    assert set(train.posicao)==set(LABELS)
    tid=set(train.player_id);testid=set(test.player_id)
    splits.append(dict(experimento=name,fonte=source,tipo=kind,features=features,treino=len(train),teste=len(test),jogadores_compartilhados=0,ids_treino=sorted(map(int,tid)),ids_teste=sorted(map(int,testid))))
    for modelname,prototype in MODELS.items():
        model=clone(prototype);model.fit(train[features],train.posicao);pred=model.predict(test[features])
        score=dict(experimento=name,fonte=source,tipo=kind,modelo=modelname,n_treino=len(train),n_teste=len(test),f1_macro=f1_score(test.posicao,pred,labels=LABELS,average='macro',zero_division=0),acuracia=accuracy_score(test.posicao,pred))
        metrics.append(score)
        report=classification_report(test.posicao,pred,labels=LABELS,output_dict=True,zero_division=0)
        reports[name+'__'+modelname]=dict(por_classe=report,matriz_confusao=confusion_matrix(test.posicao,pred,labels=LABELS).tolist(),ordem=LABELS)
        for row,p in zip(test.to_dict('records'),pred):predictions.append(dict(experimento=name,modelo=modelname,fonte=source,liga=row['liga'],temporada=row['temporada'],player_id=row['player_id'],nome=row['nome'],real=row['posicao'],previsto=p))
    print(name,'treino',len(train),'teste',len(test),flush=True)

with threadpool_limits(limits=16):
    for (league,season),g in sofa.groupby(['liga','temporada']):
        tr,te=train_test_split(g,test_size=.25,stratify=g.posicao,random_state=SEED)
        experiment(f'interno_{league}_{season}_por90',tr,te,RATES,'SofaScore','interno')
        experiment(f'interno_{league}_{season}_totais',tr,te,['minutesPlayed']+EVENTS,'SofaScore','interno_totais')
    for yearbr,yearpl in [('2024','2023-24'),('2025','2024-25')]:
        a=sofa[(sofa.liga=='BR')&(sofa.temporada==yearbr)];b=sofa[(sofa.liga=='PL')&(sofa.temporada==yearpl)]
        for train,test,name in [(a,b,f'BR{yearbr}_para_PL{yearpl}'),(b,a,f'PL{yearpl}_para_BR{yearbr}')]:
            test=test[~test.player_id.isin(train.player_id)]
            experiment(name,train,test,RATES,'SofaScore','entre_ligas')
    for league,early,late in [('BR','2024','2025'),('PL','2023-24','2024-25')]:
        train=sofa[(sofa.liga==league)&(sofa.temporada==early)];test=sofa[(sofa.liga==league)&(sofa.temporada==late)];test=test[~test.player_id.isin(train.player_id)]
        experiment(f'temporal_{league}_{early}_para_{late}_novos',train,test,RATES,'SofaScore','temporal_novos')
    train=sofa[((sofa.liga=='BR')&(sofa.temporada=='2024'))|((sofa.liga=='PL')&(sofa.temporada=='2023-24'))]
    for league,late in [('BR','2025'),('PL','2024-25')]:
        test=sofa[(sofa.liga==league)&(sofa.temporada==late)&~sofa.player_id.isin(train.player_id)]
        experiment(f'global_para_{league}_{late}_novos',train,test,RATES,'SofaScore','global_novos')
    for year,g in cart.groupby('temporada'):
        tr,te=train_test_split(g,test_size=.25,stratify=g.posicao,random_state=SEED)
        experiment(f'cartola_interno_{year}',tr,te,['appearances']+[c+'_jogo' for c in EVENTS],'Cartola','interno')
    train=cart[cart.temporada=='2024'];test=cart[(cart.temporada=='2025')&~cart.player_id.isin(train.player_id)]
    experiment('cartola_temporal_novos',train,test,['appearances']+[c+'_jogo' for c in EVENTS],'Cartola','temporal_novos')

m=pd.DataFrame(metrics);m.to_csv(RES/'metricas.csv',index=False);pd.DataFrame(predictions).to_csv(RES/'predicoes.csv',index=False);(RES/'relatorios_classes.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2));(META/'splits.json').write_text(json.dumps(splits,ensure_ascii=False,indent=2))
# Position-stratified distributions and a descriptive plot, using same season pair.
sofa.groupby(['liga','temporada','posicao'])[RATES].median().to_csv(RES/'medianas_por_posicao.csv')
fig,axes=plt.subplots(2,3,figsize=(13,7));pair=sofa[((sofa.liga=='BR')&(sofa.temporada=='2025'))|((sofa.liga=='PL')&(sofa.temporada=='2024-25'))]
for ax,c,title in zip(axes.flat,RATES,['Gols','Assistências','Amarelos','Vermelhos','Desarmes','Faltas']):
    med=pair.groupby(['posicao','liga'])[c].median().unstack().reindex(LABELS);med.plot.bar(ax=ax,rot=0);ax.set_title(title+' por 90 minutos');ax.set_xlabel('Posição');ax.legend(title='Liga')
fig.suptitle('Medianas por posição — Brasileirão 2025 e Premier League 2024/25\nJogadores de linha com pelo menos 900 minutos; mesma fonte SofaScore');fig.tight_layout();fig.savefig(FIG/'distribuicoes_por_posicao.png',dpi=150);plt.close(fig)
for kind,filename in [('interno','classificacao_interna.png'),('entre_ligas','transferencia_entre_ligas.png')]:
    t=m[(m.tipo==kind)&(m.fonte=='SofaScore')].pivot(index='experimento',columns='modelo',values='f1_macro')
    ax=t.plot.barh(figsize=(10,5),xlim=(0,1));ax.set_xlabel('F1 macro');ax.set_ylabel('');ax.set_title('Classificação de posições — '+kind.replace('_',' '));plt.tight_layout();plt.savefig(FIG/filename,dpi=150);plt.close()
manifest=dict(data='2026-11-27',python=platform.python_version(),sklearn=sklearn.__version__,semente=SEED,contrato='metadados/contrato_experimento.json',modelo_final_escolhido=False,afinacao_hiperparametros=False,intersecao_jogadores_treino_teste=0,avaliacao='Piloto com modelos fixos, holdout e testes externos de jogadores nao vistos',hash_datasets={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [DADOS/'sofascore_elegiveis.csv',DADOS/'cartola_elegiveis.csv']},modelo_serializado=None)
(META/'manifest_experimento.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
assert len(predictions)==sum(x['n_teste'] for x in metrics)
assert pd.DataFrame(predictions).previsto.isin(LABELS).all()
assert np.isfinite(m[['f1_macro','acuracia']]).all().all()
print('ANALISE CONCLUIDA',len(m),'avaliacoes',flush=True)
