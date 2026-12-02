from pathlib import Path
import json,hashlib
import pandas as pd
B=Path(__file__).resolve().parents[1]
DADOS=B/'dados';RES=B/'resultados';META=B/'metadados'
coverage=json.loads((DADOS/'cobertura.json').read_text());m=pd.read_csv(RES/'metricas.csv');paired=pd.read_csv(RES/'comparacao_mesmo_teste.csv');med=pd.read_csv(RES/'medianas_por_posicao.csv');check=pd.read_csv(DADOS/'conferencia_individual_api.csv')
# Audit all recorded API files, including the independent per-player check.
rawfiles=[]
for p in sorted((B/'raw').glob('*')):
 if p.is_file():rawfiles.append(dict(arquivo=str(p.relative_to(B)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(META/'inventario_raw.json').write_text(json.dumps(rawfiles,ensure_ascii=False,indent=2))
contract=json.loads((META/'contrato_experimento.json').read_text());contract['teste_pareado_adicional']='Mesmos jogadores do holdout interno, mesmo numero de linhas de treino; fonte externa amostrada estratificadamente com seed51; sem sobreposicao de player_id';(META/'contrato_experimento.json').write_text(json.dumps(contract,ensure_ascii=False,indent=2))
manifest=json.loads((META/'manifest_experimento.json').read_text());manifest['avaliacoes']=len(m);manifest['comparacao_pareada']='resultados/comparacao_mesmo_teste.csv';manifest['inventario_fontes']='metadados/inventario_raw.json';manifest['scripts_ordem']=['scripts/coletar.py','scripts/analisar.py','scripts/comparar_mesmo_teste.py','scripts/conferir_api.py','scripts/relatar.py'];(META/'manifest_experimento.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
# Keep only completed entries, preserving failures if any.
log=json.loads((META/'manifest_coleta.json').read_text());log=[x for x in log if 'sha256' in x or x['status']!=200];(META/'manifest_coleta.json').write_text(json.dumps(log,ensure_ascii=False,indent=2))
s='''TESTES CARTOLA E SOFASCORE — BRASILEIRAO E PREMIER LEAGUE
Consulta e execucao local: 27/11/2026

RESULTADO PRINCIPAL
Foi possivel obter dados de quatro temporadas encerradas pela API do SofaScore,
com posicao e as sete variaveis solicitadas, sem vazios observados. Isso supera
a limitacao do CSV parcial de 2026 auditado anteriormente. A coleta usa rankings
paginados DA TEMPORADA, evitando selecionar apenas quem ainda esta no elenco atual.
Ha sinal para classificar posicoes dentro e entre ligas, mas nao desempenho
perfeito nem evidencia conclusiva de equivalencia entre campeonatos.

ACESSO E CONFERENCIA DA API
Requisicoes HTTP comuns a api.sofascore.com e www.sofascore.com retornaram 403.
Com curl_cffi, no dominio www.sofascore.com, os endpoints funcionaram. Foi usada
a API original, sem proxy pago, via cliente HTTP; nao se alega homologacao da
biblioteca pysofascore. Temporadas foram identificadas pelo endpoint seasons.
As quatro classificacoes finais retornaram 20 clubes, todos com 38 jogos.
Rankings foram percorridos por posicao D/M/F/G e ate a ultima pagina informada.
Seis jogadores, um por classe D/M/F em BR2025 e PL2024/25, foram conferidos nos
endpoints de perfil e estatisticas individuais, usados pelo metodo do projeto
anterior: 12 respostas 200; os sete valores bateram com o ranking (42/42).
A concordancia e interna a mesma fonte e nao prova exatidao externa.

BASES COLETADAS E RECORTE
Fonte/liga/edicao | Registros brutos | Elegiveis | Menor qtd. por clube
'''
for r in coverage:s+=f"{r['fonte']} {r['liga']} {r['temporada']} | {r['linhas_coletadas']} | {r['elegiveis']} | {r['menor_elenco_elegivel']}\n"
s+='''
SofaScore: 2.578 registros jogador/temporada, nao pessoas distintas. Zero vazios
nas sete variaveis, posicao, clube e ID; zero IDs repetidos ou conflitantes dentro
de cada liga/edicao. Recorte principal: jogadores D/M/F com >=900 minutos,
totalizando 1.266 registros. Isso inclui jogadores regulares e reservas utilizados,
mas nao e garantia de que todos os 11 titulares de cada partida estejam presentes.
Nao houve truncamento em top100; todas as paginas retornadas foram coletadas.
Os numeros de clube sao atribuicoes do ranking da fonte, nao reconstrucao das
passagens historicas de jogadores transferidos.

Cartola: snapshots acumulados rotulados rodada38 em 2024 e 2025, 280 jogadores
de linha por ano (top14 de jogos por clube, >=10 jogos). Minutos ausentes nos
560 selecionados. Vazios em scouts: 382 em 2024 e 406 em 2025. Somente nas seis
contagens de eventos, NaN foi interpretado como zero porque o extrator expande
dicionarios esparsos; essa e uma hipotese explicita, nao imputacao validada
independentemente para cada atleta. Nao somamos snapshots acumulados.
Snapshot rodada38 nao garante totais finais da edicao.

METODOLOGIA
Alvo: posicao ampla do fornecedor — D defensor, M meio-campo, F atacante.
Goleiros excluidos. Nome, clube, ID, liga, nota/rating e posicao nao entram nas
features. Principais: gols, assistencias, amarelos, vermelhos, desarmes e faltas
por 90 minutos (SofaScore); no Cartola, seis scouts por jogo e quantidade de jogos.
Experimento secundario SofaScore: sete variaveis originais em totais, mantendo
exatamente a mesma divisao de registros para avaliar efeito da representacao.
Modelos fixos: Dummy classe mais frequente, regressao logistica (C=1, scaler,
max_iter3000), RandomForest (300 arvores, profundidade8, folha minima3).
Holdout interno: 75/25 estratificado, seed51, uma linha por jogador na base.
Padronizacao ajustada apenas no treino. Sem ajuste de hiperparametros pelo teste.
F1 macro principal: mesmo peso a cada classe. Nao e porcentagem de acerto.
Testes entre ligas: treinar em uma e testar na outra, removendo IDs compartilhados.
Temporal: treinar na edicao anterior, avaliar somente atletas da seguinte que
nao estavam no treino. Nao e a nota de todos os jogadores da temporada seguinte.
Global: juntar BR2024+PL2023/24, testar separadamente edicoes seguintes, removendo
IDs conhecidos de AMBAS as ligas do treino.
Comparacao pareada adicional: mesmo teste interno e mesmo tamanho de treino,
mas trocar origem dos jogadores de treinamento. Nenhum split tem IDs em comum
entre treino e teste. Sao 69 avaliacoes, nao 69 modelos selecionados por tuning.

RESULTADOS — F1 MACRO
'''
for kind in ['interno','entre_ligas','entre_ligas_pareado','temporal_novos','global_novos','interno_totais']:
 t=m[m.tipo.eq(kind)].pivot(index=['experimento','n_teste'],columns='modelo',values='f1_macro');s+='\n'+kind.upper()+'\n'+t.round(3).to_string()+'\n'
s+='''
INTERPRETACAO DOS TESTES
- Classificacao acima da referencia simples nas duas ligas, com erros ainda
  relevantes. Nos holdouts SofaScore por90, F1 das logisticas/RFs fica entre
  0,646 e 0,746, contra aproximadamente 0,20 do Dummy.
- Treinar no Brasil e testar na Inglaterra (teste externo completo): logistica
  F1=0,733 e 0,714; sentido inverso F1=0,670 e 0,697. Os conjuntos de teste
  externos sao maiores e diferentes dos holdouts; nao comparar essa diferenca
  diretamente como melhoria/queda por mudar a liga.
- Na comparacao com MESMO teste e MESMO tamanho de treino, logistica em BR2025
  muda de 0,665 (treino BR) para 0,592 (treino PL). Em PL2024/25 muda de 0,670
  (treino PL) para 0,696 (treino BR). Nas edicoes anteriores quase nao muda.
  Portanto nao ha queda universal, nem prova de equivalencia entre dominios.
- Os tamanhos de teste internos sao 75-83 no SofaScore e 70 no Cartola. Sao
  pilotos de uma divisao; variacao de amostragem nao foi medida com repeticoes
  ou intervalos de confianca. Nao concluir superioridade estatistica dos modelos.
- Os testes temporais em atletas novos sao viaveis nas duas ligas. Misturar as
  ligas no treino nao traz ganho uniforme: RF global atinge 0,722 em BR e 0,664
  em PL. Os testes globais excluem mais IDs e por isso diferem um pouco dos
  temporais de uma liga; nao chamar a diferenca de ganho causal da mistura.
- Cartola e SofaScore nao foram comparados como se fossem a mesma base: possuem
  jogadores, cortes, rotulos e denominadores diferentes. Nao juntamos seus IDs.

DIFERENCAS DESCRITIVAS ENTRE AS LIGAS
Medianas por90 entre jogadores com >=900min, BR2025 e PL2024/25, mesma fonte:
'''
s+=med[med.temporada.isin(['2025','2024-25'])].round(3).to_string(index=False)+'\n'
s+='''
Entre defensores, faltas por90 sao 1,147 no BR e 0,805 na PL; amarelos 0,211
contra 0,175. Entre atacantes, faltas 1,438 contra 1,024. Isso mostra diferencas
no recorte, sem demonstrar que a liga as causou: arbitragem, composicao dos
atletas, calendario e criterios do fornecedor tambem podem influenciar.
Cartoes vermelhos possuem mediana zero nos grupos; isso nao significa coluna
sem informacao nem dado ausente.

LIMITACAO IMPORTANTE DOS ROTULOS
Os rotulos sao as categorias amplas retornadas pelo filtro de posicao da API,
conferidas em seis perfis atuais; nao posicoes historicas por partida. Mohamed
Salah, por exemplo, retornou M tanto no ranking quanto no perfil. Se a regra do
projeto o considera atacante, sera necessario revisar/definir os rotulos, incluindo
pontas e alas. As metricas medem reproducao das categorias do SofaScore, nao
validam automaticamente a definicao tatica desejada pelo grupo.

RECOMENDACAO
Usar SofaScore como fonte principal para o estudo entre ligas, pois agora ha
minutos e posicao em temporadas encerradas, com coleta paginada consistente.
Manter Cartola como piloto brasileiro/comparacao de disponibilidade. Antes do
experimento final: fixar regra dos rotulos; confirmar uma amostra externa de
posicoes e scouts; decidir corte de participacao; avaliar estabilidade em mais
divisoes por jogador. Nenhum modelo foi escolhido ou publicado como definitivo.
O resultado das distribuicoes e associativo/descritivo, sem inferencia causal.

ARQUIVOS PRINCIPAIS
sofascore_coleta.csv e raw/: dados originais e respostas JSON preservadas.
sofascore_elegiveis.csv, cartola_elegiveis.csv: recortes realmente utilizados.
sofascore_exclusoes.csv: motivo das exclusoes por jogador/temporada.
cobertura.csv, lacunas_sofascore.csv: cobertura e vazios.
metricas.csv: todas as 69 avaliacoes com tamanhos de treino/teste.
predicoes.csv e relatorios_classes.json: erros, metricas por classe e confusoes.
comparacao_mesmo_teste.csv/png: comparacao controlada do dominio do treino.
distribuicoes_por_posicao.png e medianas_por_posicao.csv: perfis descritivos.
splits.json, splits_pareados.json: IDs das particoes para auditoria de vazamento.
contrato_experimento.json e manifest_experimento.json: regras e configuracao.
conferencia_individual_api.csv: verificacao dos seis atletas nos endpoints originais.
manifest_coleta.json e inventario_raw.json: origem, status e hashes dos arquivos.

COMO REPRODUZIR
Usar o Python .venv da disciplina; requer pandas, numpy, scikit-learn,
matplotlib, requests, curl_cffi e threadpoolctl. Rodar na ordem:
coletar.py, analisar.py, comparar_mesmo_teste.py, conferir_api.py, relatar.py.
Nao depende de cache /tmp. Requests/JSON brutos sao reaproveitados se presentes.
Os scripts sao materiais de pesquisa; nao foi gerado notebook de entrega.

FONTES
https://github.com/henriquepgomide/caRtola
https://github.com/wiUl/scrapping-brasileirao-sofascore
https://www.sofascore.com/api/v1/unique-tournament/325/seasons
https://www.sofascore.com/api/v1/unique-tournament/17/seasons
'''
(B/'RELATORIO.txt').write_text('\n'.join(line.rstrip() for line in s.splitlines())+'\n')
# Export integrity checks; source contract and split identities must agree.
assert len(m)==69 and m[['f1_macro','acuracia']].notna().all().all()
preds=pd.read_csv(RES/'predicoes.csv');assert len(preds)==m.n_teste.sum()
for fname in ['splits.json','splits_pareados.json']:
 for split in json.loads((META/fname).read_text()):assert not set(split['ids_treino'])&set(split['ids_teste'])
assert check.campos_comparados.eq(7).all() and check.divergencias.fillna('').eq('').all()
assert pd.read_csv(DADOS/'lacunas_sofascore.csv').vazios.eq(0).all()
print('RELATORIO E VALIDACAO CONCLUIDOS',B/'RELATORIO.txt')
