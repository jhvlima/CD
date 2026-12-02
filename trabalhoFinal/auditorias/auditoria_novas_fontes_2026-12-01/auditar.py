from pathlib import Path
import json,io,re,hashlib,collections
import requests,pandas as pd
B=Path(__file__).parent;DATA=B.parents[1]/'data';RAW=B/'raw';RAW.mkdir(exist_ok=True)
repo='imadeddine-belkat/Premier-League-Stats'
tree=requests.get(f'https://api.github.com/repos/{repo}/git/trees/main',params={'recursive':1},timeout=30).json();(RAW/'primeiro_repositorio_tree.json').write_text(json.dumps(tree));sha=tree['sha']
remote=collections.defaultdict(list)
for x in tree.get('tree',[]):
 match=re.fullmatch(r'pl_stats/([^/]+)/players_stats/(\d{4}-\d{2})_players_stats.csv',x['path'])
 if match:remote[match[2]].append(x['path'])
local_seasons={p.name[:7] for p in DATA.glob('*.csv')}
pd.DataFrame([dict(temporada=s,arquivos_clubes=len(v),existe_local=s in local_seasons) for s,v in sorted(remote.items())]).to_csv(B/'temporadas_repositorio_completo.csv',index=False)
# Source comparison artifact, without overwriting the user's files.
url='https://raw.githubusercontent.com/ethankaufman/PL-History-Dashboard/main/data/player_seasons.csv';r=requests.get(url,timeout=40);r.raise_for_status();(RAW/'player_seasons.csv').write_bytes(r.content);simple=pd.read_csv(io.BytesIO(r.content));print('SEGUNDO',simple.shape,list(simple.columns))
summary=[];miss=[];frames=[];localmeta=[]
core=['gamesPlayed','appearances','timePlayed','goals','goalAssists','yellowCards','totalRedCards','totalTackles','totalFoulsConceded','savesMade']
for p in sorted(DATA.glob('*.csv')):
 d=pd.read_csv(p,low_memory=False).copy();d['_arquivo']=p.name;frames.append(d);reg=d[pd.to_numeric(d.timePlayed,errors='coerce').ge(900)]
 summary.append(dict(fonte='local_primeiro',temporada=p.name[:7],linhas=len(d),ids=d.playerId.nunique(),clubes=d.team_name.nunique(),colunas=len(d.columns)-1,duplicatas_jogador=int(d.playerId.duplicated().sum()),duplicatas_jogador_clube=int(d.duplicated(['playerId','team_id']).sum()),sem_minutos=int(d.timePlayed.isna().sum()),minutos_zero=int(d.timePlayed.eq(0).sum()),regulares_900=len(reg),regulares_seis_scouts_completos=int(reg[['goals','goalAssists','yellowCards','totalRedCards','totalTackles','totalFoulsConceded']].notna().all(axis=1).sum()),posicao_vazia=int(d.position.isna().sum()),max_jogos=float(d.gamesPlayed.max()),classes=d.position.value_counts().to_dict()))
 for c in core:
  miss.append(dict(temporada=p.name[:7],campo=c,presente=c in d,linhas=len(d),vazios=int(d[c].isna().sum()) if c in d else len(d),regulares_900=len(reg),vazios_regulares=int(reg[c].isna().sum()) if c in d else len(reg)))
 localmeta.append(dict(arquivo=str(p.relative_to(B.parents[1])),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size))
pd.DataFrame(summary).to_csv(B/'resumo_primeiro_local.csv',index=False);pd.DataFrame(miss).to_csv(B/'lacunas_primeiro_local.csv',index=False)
first=pd.concat(frames,ignore_index=True)
# Canonical season labels for a comparison only, not a dataset merge.
simple=simple.copy();simple['_season']=simple.season.str.replace('–','-',regex=False);first['_season']=first.season.str.replace('–','-',regex=False)
sm=[]
for s,d in simple.groupby('_season'):
 sm.append(dict(temporada=s,linhas=len(d),ids=d.player_id.nunique(),clubes=d.club.nunique(),duplicatas_jogador=int(d.player_id.duplicated().sum()),duplicatas_jogador_clube=int(d.duplicated(['player_id','club']).sum()),sem_minutos=int(d.minutes.isna().sum()),regulares_900=int(d.minutes.ge(900).sum()),vazios_campos_numericos=int(d[['appearances','goals','assists','clean_sheets','yellow_cards','red_cards','minutes']].isna().sum().sum()),posicao_vazia=int(d.position.isna().sum()),max_jogos=float(d.appearances.max())))
pd.DataFrame(sm).to_csv(B/'resumo_segundo.csv',index=False)
# Compare only unambiguous single-player rows in both sources, never fuzzy name matches.
a=first[~first.duplicated(['_season','playerId'],keep=False)];b=simple[~simple.duplicated(['_season','player_id'],keep=False)]
pairs=a.merge(b,left_on=['_season','playerId'],right_on=['_season','player_id'],suffixes=('_rich','_simple'))
compare=[]
for x,y in [('timePlayed','minutes'),('gamesPlayed','appearances_simple'),('goals_rich','goals_simple'),('goalAssists','assists'),('yellowCards','yellow_cards'),('totalRedCards','red_cards'),('position_rich','position_simple')]:
 if x not in pairs or y not in pairs:continue
 q=pairs[pairs[x].notna()&pairs[y].notna()];compare.append(dict(campo_primeiro=x,campo_segundo=y,pares_com_valores=len(q),iguais=int(q[x].eq(q[y]).sum()),divergentes=int(q[x].ne(q[y]).sum())))
pd.DataFrame(compare).to_csv(B/'comparacao_ids_inequivocos.csv',index=False)

zeros=[]
for x,y in [('goals_rich','goals_simple'),('goalAssists','assists'),('timePlayed','minutes'),('gamesPlayed','appearances_simple')]:
 q=pairs[pairs[x].isna()];zeros.append(dict(campo=x,ausentes_pareados=len(q),segundo_zero=int(q[y].eq(0).sum()),segundo_positivo=int(q[y].gt(0).sum()),segundo_vazio=int(q[y].isna().sum())))
pd.DataFrame(zeros).to_csv(B/'conferencia_vazios.csv',index=False)

# Historical sparse records vs all-zero and roster-only records.
for s in ['2019-20','2024-25','2026-27']:
 d=first[first._season.eq(s)];print('LOCAL',s,'regular',len(d[d.timePlayed.ge(900)]),'scoutNULL',d[d.timePlayed.ge(900)][core].isna().sum().to_dict())
print('SIMPLES temporadas',sorted(simple._season.unique()),'vazios',simple.isna().sum().to_dict())
print('COMPARACAO',compare,'linhas',len(pairs));print('SALAH FIRST',first[first.playerName.str.contains('Salah',na=False)][['season','position','timePlayed','goals','totalFoulsConceded']].tail(3).to_dict('records'));print('SALAH SECOND',simple[simple.player.str.contains('Salah',na=False)][['season','position','minutes','goals']].tail(3).to_dict('records'))
# Validate that a sample in the first repo corresponds to the local data.
p='pl_stats/Arsenal_3/players_stats/2024-25_players_stats.csv';rr=requests.get(f'https://raw.githubusercontent.com/{repo}/{sha}/{p}',timeout=30);rr.raise_for_status();(RAW/'arsenal_2024-25_players_stats.csv').write_bytes(rr.content)
remote_df=pd.read_csv(io.BytesIO(rr.content));loc=first[(first._season=='2024-25')&(first.team_folder=='Arsenal_3')];common=[c for c in remote_df if c in loc];aa=loc[common].sort_values('playerId').reset_index(drop=True);bb=remote_df[common].sort_values('playerId').reset_index(drop=True);same=aa.equals(bb);print('AMOSTRA_ARSENAL',same,len(aa),len(bb))
(B/'manifest.json').write_text(json.dumps(dict(data='2026-12-01',primeiro_repo=repo,revisao=sha,segundo_url=url,segundo_sha256=hashlib.sha256(r.content).hexdigest(),arquivos_locais=localmeta,linhas_uniao_primeiro=len(first),linhas_segundo=len(simple),pares_id_season_unicos=len(pairs),arsenal_amostra_igual=same),ensure_ascii=False,indent=2))
print('RESUMO LOCAL',pd.DataFrame(summary).drop(columns='classes').to_string(index=False));print('TEMPORADAS REMOTAS',[(s,len(v)) for s,v in sorted(remote.items())])
