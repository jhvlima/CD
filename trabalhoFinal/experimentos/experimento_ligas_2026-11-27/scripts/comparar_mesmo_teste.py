"""Compara origem do treino mantendo os jogadores de teste e o tamanho do treino."""
from pathlib import Path
import json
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
from sklearn.metrics import f1_score,accuracy_score,classification_report,confusion_matrix
from threadpoolctl import threadpool_limits

B=Path(__file__).resolve().parents[1];DADOS=B/'dados';RES=B/'resultados';FIG=B/'figuras';META=B/'metadados';d=pd.read_csv(DADOS/'sofascore_elegiveis.csv');metrics=[];predictions=[];reports={};splits=[]
features=[c+'_90' for c in ['goals','assists','yellowCards','redCards','tackles','fouls']];labels=['D','M','F']
with threadpool_limits(limits=16):
 for br,pl in [('2024','2023-24'),('2025','2024-25')]:
  a=d[(d.liga=='BR')&(d.temporada==br)];b=d[(d.liga=='PL')&(d.temporada==pl)]
  for target,source in [(a,b),(b,a)]:
   within,test=train_test_split(target,test_size=.25,stratify=target.posicao,random_state=51)
   source=source[~source.player_id.isin(test.player_id)]
   train,_=train_test_split(source,train_size=len(within),stratify=source.posicao,random_state=51)
   assert not set(train.player_id)&set(test.player_id)
   name=f'pareado_{source.liga.iloc[0]}{source.temporada.iloc[0]}_para_{target.liga.iloc[0]}{target.temporada.iloc[0]}'
   splits.append(dict(experimento=name,treino=len(train),teste=len(test),ids_treino=sorted(map(int,train.player_id)),ids_teste=sorted(map(int,test.player_id)),jogadores_compartilhados=0))
   models={'Dummy':DummyClassifier(strategy='most_frequent'),'Logistica':make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,random_state=51)),'RandomForest':RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=3,random_state=51,n_jobs=-1)}
   for modelname,model in models.items():
    model.fit(train[features],train.posicao);pred=model.predict(test[features]);metrics.append(dict(experimento=name,fonte='SofaScore',tipo='entre_ligas_pareado',modelo=modelname,n_treino=len(train),n_teste=len(test),f1_macro=f1_score(test.posicao,pred,labels=labels,average='macro',zero_division=0),acuracia=accuracy_score(test.posicao,pred)))
    reports[name+'__'+modelname]=dict(por_classe=classification_report(test.posicao,pred,labels=labels,output_dict=True,zero_division=0),matriz_confusao=confusion_matrix(test.posicao,pred,labels=labels).tolist(),ordem=labels)
    for row,p in zip(test.to_dict('records'),pred):predictions.append(dict(experimento=name,modelo=modelname,fonte='SofaScore',liga=row['liga'],temporada=row['temporada'],player_id=row['player_id'],nome=row['nome'],real=row['posicao'],previsto=p))
   print(name,len(train),len(test),flush=True)
for filename,extra in [('metricas.csv',pd.DataFrame(metrics)),('predicoes.csv',pd.DataFrame(predictions))]:
 old=pd.read_csv(RES/filename);old=old[~old.experimento.str.startswith('pareado_')];pd.concat([old,extra],ignore_index=True).to_csv(RES/filename,index=False)
old=json.loads((RES/'relatorios_classes.json').read_text());old.update(reports);(RES/'relatorios_classes.json').write_text(json.dumps(old,ensure_ascii=False,indent=2));(META/'splits_pareados.json').write_text(json.dumps(splits,ensure_ascii=False,indent=2))
rows=[];allm=pd.read_csv(RES/'metricas.csv')
for league,season,origin in [('BR','2024','PL2023-24'),('BR','2025','PL2024-25'),('PL','2023-24','BR2024'),('PL','2024-25','BR2025')]:
 for model in ['Logistica','RandomForest']:
  local=allm[(allm.experimento==f'interno_{league}_{season}_por90')&(allm.modelo==model)].iloc[0]
  cross=allm[(allm.experimento==f'pareado_{origin}_para_{league}{season}')&(allm.modelo==model)].iloc[0]
  assert local.n_treino==cross.n_treino and local.n_teste==cross.n_teste
  rows.append(dict(liga_teste=league,temporada=season,modelo=model,n_treino=int(local.n_treino),n_teste=int(local.n_teste),f1_treino_mesma_liga=local.f1_macro,f1_treino_outra_liga=cross.f1_macro,diferenca=cross.f1_macro-local.f1_macro))
pd.DataFrame(rows).to_csv(RES/'comparacao_mesmo_teste.csv',index=False)
t=pd.DataFrame(rows);p=t[t.modelo=='Logistica'].copy();p['teste']=p.liga_teste+' '+p.temporada;p=p.set_index('teste')[['f1_treino_mesma_liga','f1_treino_outra_liga']];p.columns=['Treino na mesma liga','Treino na outra liga'];ax=p.plot.barh(figsize=(10,5),xlim=(0,1));ax.set_xlabel('F1 macro');ax.set_ylabel('Liga de teste');ax.set_title('Regressão logística: mesmos jogadores de teste e mesmo tamanho de treino');plt.tight_layout();plt.savefig(FIG/'comparacao_mesmo_teste.png',dpi=150);plt.close()
print(pd.DataFrame(rows).round(3).to_string(index=False))
