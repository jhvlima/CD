from pathlib import Path
import json,hashlib
import pandas as pd,numpy as np,joblib
B=Path(__file__).resolve().parents[1]
DADOS=B/'dados';RES=B/'resultados';META=B/'metadados'
m=pd.read_csv(RES/'metricas.csv');cv=pd.read_csv(RES/'selecao_cv.csv');imp=pd.read_csv(RES/'importancias_permutacao.csv');meta=json.loads((META/'manifest_experimento.json').read_text());coverage=pd.read_csv(DADOS/'cobertura.csv');splits=json.loads((META/'splits.json').read_text())
name_map={'goals_90':'gols','assists_90':'assistencias','yellowCards_90':'amarelos','redCards_90':'vermelhos','tackles_90':'desarmes','fouls_90':'faltas cometidas','interceptions_90':'interceptacoes','saves_90':'defesas','goalsConceded_90':'gols sofridos'}
# Exemplos reais do caminho percorrido pela árvore selecionada no holdout.
data=pd.read_csv(DADOS/'dados_elegiveis.csv');test=data[(data.liga=='BR')&(data.temporada=='2024')&data.player_id.isin(splits['holdout'])].copy();bundle=joblib.load(RES/'modelos.joblib')['selecionado_Arvore'];model=bundle['model'];features=[str(f) for f in bundle['features']];test['previsto']=model.predict(test[features]);examples=[]
chosen=[]
for label in ['D','M','F','G']:
 q=test[(test.posicao==label)&(test.previsto==label)]
 if len(q):chosen.append(q.iloc[0])
chosen.extend(row for _,row in test[test.posicao!=test.previsto].head(4).iterrows())
for row in chosen:
 arr=row[features].to_numpy(dtype=float).reshape(1,-1);path=model.decision_path(pd.DataFrame(arr,columns=features)).indices;rules=[]
 for node in path:
  i=model.tree_.feature[node]
  if i<0:continue
  f=features[i];threshold=model.tree_.threshold[node];rules.append(f'{name_map[f]}/90 = {row[f]:.3f} '+('<=' if row[f]<=threshold else '>')+f' {threshold:.3f}')
 examples.append(dict(player_id=int(row.player_id),nome=row.nome,real=row.posicao,previsto=row.previsto,caminho='; '.join(rules)))
pd.DataFrame(examples).to_csv(RES/'exemplos_arvore_holdout.csv',index=False)
summary=m[m.modelo.isin(['Logistica','Arvore','RandomForest'])].pivot(index=['modelo','conjunto'],columns='teste',values='f1_macro');summary.to_csv(RES/'resumo_f1.csv')
text='''FEATURE SELECTION E FEATURE IMPORTANCE — EXECUCAO EM 01/12/2026

CONCLUSAO
A selecao reduziu nove atributos para quatro: gols, desarmes, interceptacoes e
 defesas, todos por90min. A regressao logistica com quatro atributos apresentou
F1macro0,744 no holdout, frente a0,748 com nove. Nos testes externos houve pequenas
quedas da logistica reduzida. Nao e prova de equivalencia estatistica; trata-se
 de experimento exploratorio com uma divisao e poucos goleiros no holdout.
Foram avaliadas quatro classes: D defesa, M meio, F ataque e G goleiro.

BASE E METODOLOGIA
'''
text+=coverage.to_string(index=False)+'\n'
text+='''
Fonte unica SofaScore, coleta por posicao e por todas as paginas informadas para
BR2024, BR2025, PL2023/24, PL2024/25. 2.578 registros brutos e 1.368 elegiveis,
com >=900min; nenhum vazio nos campos usados e nenhum ID repetido na mesma
liga/temporada. Sem imputar ausencias como zero.
Unidade: jogador/temporada; todas as nove contagens foram convertidas por90min.
Nome, ID, clube, liga, rating e posicao ficaram fora das features. Minutos sao
 denominador e filtro, nao atributo de entrada.
A posicao e a categoria ampla da fonte, nao uma reconstrucao historica por jogo.
A revisao manual desses rotulos continua necessaria (pontas/alas em particular).
As temporadas ja foram consultadas em pilotos anteriores: esta e exploracao,
nao confirmacao independente em dados nunca vistos em todo o projeto.

Treino: 265 jogadores de BR2024; holdout:89, estratificado, seed51.
Os mesmos modelos ajustados SOMENTE nesses 265 jogadores foram aplicados a
 todos os testes. Nao houve refit em todo o BR2024, ajuste ou selecao pelos testes.
Testes externos removem os IDs presentes no treino:
'''
text+=pd.read_csv(DADOS/'sobreposicoes_externas.csv').to_string(index=False)+'\n'
text+='''
Novos significa nao presentes nos 265 de treino, nao novatos no futebol; jogadores
 do holdout podem reaparecer em testes de outra temporada. Os testes sao separados,
nao agrupados como observacoes independentes.
PL2023/24 e transferencia entre ligas, nao previsao estritamente futura no tempo.
BR2025 e posterior; PL2024/25 testa outro campeonato com calendario diferente.

FEATURE SELECTION
RFE com regressao logistica C1, max_iter3000 e StandardScaler. Cinco folds
estratificados apenas no treino; escala e eliminacao reajustadas dentro de cada
fold, sem usar o holdout. Quantidade candidata de atributos:3..9.
Regra predefinida: escolher o menor k cuja media fique dentro de um erro-padrao
 da melhor media. Nao e escolher o maior escore no teste.
'''
text+=cv[['k','media','desvio','erro_padrao']].round(4).to_string(index=False)+'\n'
text+=f"\nMelhor media de CV: k=6; limiar pela regra: {meta['limiar_cv']:.4f}; escolhidos: k={meta['k']}.\n"
text+='Os quatro atributos foram selecionados em todos os cinco ajustes de estabilidade.\n'
text+='''
O subconjunto e escolhido com logistica e compartilhado com arvore e floresta
para comparacao. Nao pressupor que seja o subconjunto otimo de todos os modelos.
Correlacoes sao calculadas apenas no treino e salvas; nao houve eliminacao
 manual adicional orientada pelo teste.

MODELOS FIXOS
Dummy: classe mais frequente. Logistica: C1, scaler, max_iter3000.
Arvore: profundidade3, minimo8 exemplos por folha.
RandomForest:300 arvores, profundidade8, minimo3 por folha.
Conjunto completo9 atributos versus conjunto selecionado4; Dummy so no completo.
Sem pesos de classe, oversampling, busca adicional ou escolha de limiares.

RESULTADOS — F1 MACRO DAS QUATRO CLASSES
'''
text+=summary.round(3).to_string()+'\n'
text+='''
Dummy: F1macro entre0,141 e0,147 conforme o teste. Acuracia, resultados por classe,
 matrizes de confusao e previsoes individuais estao nos arquivos de evidencia.
Em quatro classes, logistica completa variou de0,748 a0,784; reduzida de0,743 a0,767.
A arvore de profundidade3 e legivel, mas perde desempenho: cerca de0,658 a0,691.
A RandomForest nao superou a logistica nesta divisao. A reducao ajudou a floresta
 no holdout (0,694 ->0,718), mas prejudicou os testes externos; nao ha ganho uniforme.
Essas notas nao devem ser comparadas diretamente aos pilotos antigos de tres
classes, outro snapshot/selecionados e outros conjuntos de treinamento.

CONTROLE DO EFEITO DOS GOLEIROS
A logistica completa teve F1=1,0 na classe G nos quatro testes. Entre os verdadeiros
jogadores de linha, as notas do MESMO classificador de quatro classes sao:
'''
text+=m[m.modelo=='Logistica'].pivot(index='conjunto',columns='teste',values='f1_macro_linha').round(3).to_string()+'\n'
text+='''
Essa avaliacao condicional nao e novo treinamento de tres classes. Mostra que
acertar goleiros torna a media geral mais alta, enquanto defesa/meio/ataque
continuam sendo uma tarefa mais dificil. O holdout tem somente6 goleiros.

FEATURE IMPORTANCE
Permutacao pos-hoc,20 repeticoes, nos modelos completos, em holdoutBR2024,
BR2025 e PL2024/25, tanto quatro classes como verdadeiros jogadores de linha.
O modelo permanece fixo; embaralhamos uma coluna e medimos a queda no F1macro.
Nao usamos essas importancias para refazer a selecao ou os modelos.
Desvio registrado mede variacao das permutacoes, nao intervalo de confianca
amostral. Importancia descreve dependencia da previsao, nao causalidade.
RandomForest, todas as classes:
'''
text+=imp[(imp.modelo=='RandomForest')&(imp.recorte=='quatro_classes')].pivot(index='atributo',columns='teste',values='media').round(3).to_string()+'\n'
text+='''
Interceptacoes e gols aparecem entre os atributos de maior importancia da
RandomForest, com desarmes mais relevantes na Premier League deste recorte.
Na logistica, defesas tem grande importancia para distinguir goleiros: queda
media de0,239 ao permutar defesas no holdout. Na floresta completa, a mesma
coluna teve importancia individual quase zero. Nao significa que defesas nao
sejam uteis: o efeito depende do modelo e pode ser substituido por outros
atributos associados ao goleiro. Importancia por permutacao individual pode
ser diluida por redundancia/correlacao entre variaveis.
Importancias negativas significam que embaralhar a coluna melhorou o F1 medio
neste teste; podem indicar ruido, redundancia ou instabilidade. Nao sao prova
 de efeito protetor nem autorizam remover atributos a partir do teste.

EXPLICACOES POR CLASSE E REGRAS
Coeficientes padronizados estao em coeficientes_logistica.csv e coeficientes.png.
Na logistica completa: coeficiente de gols e positivo para F; interceptacoes
 para D; desarmes para M; defesas para G. A leitura e condicional aos outros
atributos e parametrizacao multiclasse, nao uma regra causal universal.
A arvore selecionada usa interceptacoes, defesas e desarmes; gols foi selecionado
pelo RFE/logistica, mas nao foi usado em uma divisao da pequena arvore.
Regras exatas em regras_arvore_selecionado.txt; diagrama em arvore_selecionado.png.
Exemplos corretos por classe e alguns erros reais do holdout estao em
exemplos_arvore_holdout.csv, incluindo o caminho de decisoes percorrido.

ARTEFATOS E REPRODUCAO
coletar.py: rankings, quatro posicoes, todas as paginas; raw/ preserva JSONs.
executar.py: prepara, seleciona, treina, avalia, explica e verifica modelos.
relatar.py: consolida resultados e exemplos, sem treinar novamente.
contrato.json: regras definidas antes da execucao.
manifest_experimento.json, splits.json: versoes, hash e IDs das divisoes.
selecao_cv.csv/png, atributos_selecionados.csv, estabilidade_selecao.csv: selecao.
metricas.csv, metricas_classes.json, predicoes.csv, resumo_f1.csv: avaliacao.
importancias_permutacao.csv, importancia_RF_*.png: importancia.
modelos.joblib: sete modelos ajustados nos265 de treino; nao refit operacional.
A carga dos sete modelos e igualdade das previsoes apos recarga foram verificadas.
Verificadas intersecao nula de IDs treino/testes, previsoes validas, metricas
finitas, completude dos campos, IDs unicos e contagens dos artefatos.
Nao houve commit nem alteracao dos experimentos anteriores.

PROXIMO PASSO CIENTIFICO
Fixar o criterio dos rotulos, repetir a avaliacao com outras divisoes/edicoes
 e reservar confirmacao independente. Nao declarar superioridade estatistica,
equivalencia entre ligas ou causalidade a partir deste piloto.

REFERENCIAS TECNICAS
https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.RFE.html
https://scikit-learn.org/stable/modules/permutation_importance.html
'''
(B/'RELATORIO.txt').write_text('\n'.join(line.rstrip() for line in text.splitlines())+'\n')
# Compact completed HTTP records and inventory the immutable source files.
http=json.loads((META/'manifest_coleta.json').read_text());http=[x for x in http if 'sha256' in x or x['status']!=200];(META/'manifest_coleta.json').write_text(json.dumps(http,ensure_ascii=False,indent=2))
inventory=[dict(arquivo=str(p.relative_to(B)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted((B/'raw').glob('*')) if p.is_file()];(META/'inventario_raw.json').write_text(json.dumps(inventory,indent=2))
assert len(m)==28 and m.n_atributos.isin([4,9]).all()
assert not set(splits['treino'])&set(splits['holdout'])
for ids in splits['testes'].values():assert not set(ids)&set(splits['treino'])
for fold in splits['cv']:assert not set(fold['treino'])&set(fold['validacao']) and not (set(fold['treino'])|set(fold['validacao']))&set(splits['holdout'])
assert len(pd.read_csv(RES/'predicoes.csv'))==int(m.n_teste.sum())
assert np.isfinite(imp[['media','desvio_permutacoes']]).all().all()
assert len(examples)>=4
print('RELATORIO E CHECAGENS CONCLUIDOS',B/'RELATORIO.txt')
