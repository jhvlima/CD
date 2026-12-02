from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
B=Path(__file__).parent
s=pd.read_csv(B/'cobertura_sofascore.csv');c=pd.read_csv(B/'cobertura_cartola.csv');years=list(range(2014,2027))
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans'})
fig,axes=plt.subplots(3,1,figsize=(20,10.5),gridspec_kw={'height_ratios':[1.4,2,2]})
cmap=plt.get_cmap('RdYlGn').copy();cmap.set_bad('#e2e4e7')
def heat(ax,data,names,title,annotations):
 im=ax.imshow(np.ma.masked_invalid(data),aspect='auto',vmin=0,vmax=100,cmap=cmap)
 ax.set_xticks(range(len(years)),years);ax.set_yticks(range(len(names)),names);ax.set_title(title,loc='left',fontweight='bold',pad=12)
 ax.set_xticks(np.arange(-.5,len(years),1),minor=True);ax.set_yticks(np.arange(-.5,len(names),1),minor=True);ax.grid(which='minor',color='white',linewidth=3);ax.tick_params(which='minor',bottom=False,left=False)
 for row in range(len(names)):
  for col in range(len(years)):ax.text(col,row,annotations[row][col],ha='center',va='center',fontsize=10,color='#171717')
 return im
# Source specific measures intentionally separated.
data=np.full((2,13),np.nan);ann=[[],[]]
for j,year in enumerate(years):
 r=c[c.ano_inicio.eq(year)].iloc[0]
 if r.rodadas>0:data[0,j]=r.pct_rodadas;ann[0].append(f'{int(r.rodadas)}/38'+(' *' if year==2026 else ''))
 else:ann[0].append('sem CSV')
 ann[1].append('não se aplica')
im=heat(axes[0],data,['Cartola · Brasileirão','Cartola · Premier League'],'1. Cartola — presença de rodadas nos arquivos (não mede completude das partidas)',ann)
axes[0].text(0,-.39,'Minutos padronizados não disponíveis nos CSVs recentes; há diferenças de formato e de definição dos scouts entre anos.',transform=axes[0].transAxes,fontsize=10)
data=np.full((2,13),np.nan);ann=[[],[]]
for i,league in enumerate(['BR','PL']):
 for j,year in enumerate(years):
  r=s[(s.liga==league)&(s.ano_inicio==year)].iloc[0]
  if r.status=='ok' and pd.notna(r.pct_completos):
   data[i,j]=r.pct_completos;ann[i].append(f'{r.pct_completos:.1f}%'+f'\nn={int(r.regulares_900)}')
  else:ann[i].append('erro/sem retorno')
heat(axes[1],data,['SofaScore · Brasileirão','SofaScore · Premier League'],'2. SofaScore — % dos jogadores com ≥900 min que têm os 7 atributos preenchidos',ann)
axes[1].text(0,-.23,'Atributos: minutos, gols, assistências, amarelos, vermelhos, desarmes e faltas. n = jogadores retornados com ≥900 min, incluindo goleiros.',transform=axes[1].transAxes,fontsize=10)
data=np.full((2,13),np.nan);ann=[[],[]]
for i,league in enumerate(['BR','PL']):
 for j,year in enumerate(years):
  r=s[(s.liga==league)&(s.ano_inicio==year)].iloc[0]
  if r.status=='ok':
   data[i,j]=100*r.partidas_tabela/r.partidas_esperadas;ann[i].append(f'{int(r.partidas_tabela)}/{int(r.partidas_esperadas)}'+(' *' if r.partidas_tabela<r.partidas_esperadas else ''))
  else:ann[i].append('não verificado')
heat(axes[2],data,['SofaScore · Brasileirão','SofaScore · Premier League'],'3. SofaScore — partidas computadas na classificação / esperadas na edição',ann)
axes[2].set_xlabel('Ano inicial da temporada — Premier League: 2019 significa 2019/20; Brasileirão: 2020 significa edição 2020',labelpad=10)
for ax in axes:
 # Pandemic affected calendar; border, not a completeness category.
 for row,cols in [(0,[2020,2021]),(1,[2019,2020])]:
  if ax is axes[0] and row==1:continue
  for y in cols:ax.add_patch(Rectangle((years.index(y)-.46,row-.44),.92,.88,fill=False,edgecolor='#663399',linewidth=2.5))
fig.suptitle('Mapa de cobertura dos dados de jogadores — consulta em 27/11/2026',fontsize=19,fontweight='bold',y=.99)
fig.text(.07,.02,'Contorno roxo: edições cujo calendário foi afetado pela pandemia. * = cobertura parcial/em andamento; não significa falha de coleta.\n0% no painel 2 não significa ausência de jogadores: significa que nenhum dos regulares tem TODOS os 7 campos. Partidas completas não garantem scouts completos.',fontsize=10)
fig.subplots_adjust(left=.16,right=.94,top=.92,bottom=.12,hspace=.73)
cax=fig.add_axes([.957,.31,.012,.36]);cb=fig.colorbar(im,cax=cax);cb.set_label('Cobertura na medida de cada painel (%)')
fig.savefig(B/'mapa_cobertura.png',dpi=170,bbox_inches='tight');fig.savefig(B/'mapa_cobertura.pdf',bbox_inches='tight');plt.close(fig)
combined=[]
for year in years:
 row=c[c.ano_inicio.eq(year)].iloc[0];rec={'ano_inicio':year,'cartola_BR_rodadas':int(row.rodadas),'cartola_BR_faltantes':row.rodadas_ausentes,'cartola_PL':'nao se aplica'}
 for league in ['BR','PL']:
  r=s[(s.liga==league)&(s.ano_inicio==year)].iloc[0]
  for f in ['temporada','jogadores','regulares_900','regulares_completos','pct_completos','partidas_tabela','partidas_esperadas','status']:rec[f'sofa_{league}_{f}']=r.get(f)
 combined.append(rec)
pd.DataFrame(combined).to_csv(B/'tabela_comparativa.csv',index=False)
s.sort_values(['liga','ano_inicio']).to_csv(B/'cobertura_sofascore.csv',index=False)
notes='''COMO LER O MAPA DE COBERTURA
Consulta: 27/11/2026. Nenhum modelo foi treinado nesta etapa.

Os paineis medem coisas diferentes e nao devem ser comparados como uma nota unica:
1. Cartola: numero de rodadas representadas em CSVs/scouts, de 38 esperadas.
   A cor verde significa presenca das rodadas, nao cobertura de todas as partidas,
   jogadores, minutos ou valores finais. Minutos padronizados faltam nos recentes.
2. SofaScore: porcentagem de jogadores retornados com >=900min para os quais os
   sete atributos estao todos nao nulos. n e o numero desses regulares, incluindo
   goleiros. Zero e valor valido; campo nulo nao foi convertido em zero.
   O denominador nao e uma lista externa de jogadores que deveriam existir:
   nao comprova recall da coleta nem que todos os titulares foram capturados.
3. SofaScore: jogos computados na classificacao: soma dos jogos dos clubes /2.
   Com 20 clubes em turno e returno, sao 380 esperados. Isso nao e uma contagem
   de partidas com estatisticas individuais disponiveis, nem auditoria jogo a jogo.

A Premier League usa temporadas de dois anos. A coluna 2019 representa 2019/20.
Brasileirao 2020 e identificado na API como 20/21. Agrupar por ano civil pode
separar indevidamente essa edicao, que terminou em fevereiro de 2021.
Pandemia alterou o calendario; nao pressupor que retirou jogos da edicao.
Em 2026/27, PL esta em andamento. Brasileirao2026 tambem pode estar em andamento.
Rodadas ainda nao jogadas nao sao lacunas da base.

As quatro bases ja coletadas neste mesmo dia foram reutilizadas; demais temporadas
SofaScore foram consultadas com paginacao ate a ultima pagina retornada. Erro HTTP
ou de parsing fica explicitamente marcado como erro, nao como zero cobertura.
Dados brutos novos e manifestos estao em raw/ e manifest.json. Bases reutilizadas
estao em ../../experimentos/experimento_ligas_2026-11-27/. O script usa requests e curl_cffi.
Nas temporadas antigas do Cartola, as rodadas sao extraidas da coluna Rodada do
scouts_raw; nos anos recentes, dos nomes dos arquivos rodada-N.csv.

FONTES E EVIDENCIAS
https://github.com/henriquepgomide/caRtola
https://www.sofascore.com/api/v1/unique-tournament/325/seasons
https://www.sofascore.com/api/v1/unique-tournament/17/seasons
https://www.cbf.com.br/futebol-brasileiro/tabelas/campeonato-brasileiro/serie-a/2020
https://www.premierleague.com/en/news/1702418
'''
(B/'LEITURA_DO_MAPA.txt').write_text(notes)
assert len(s)==26 and len(c)==13
assert not s.duplicated(['liga','ano_inicio']).any()
print('MAPA GERADO',B/'mapa_cobertura.png')
print(pd.DataFrame(combined).to_string(index=False))
