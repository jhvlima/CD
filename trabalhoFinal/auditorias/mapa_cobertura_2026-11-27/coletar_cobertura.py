from pathlib import Path
import json,time,threading,hashlib,concurrent.futures,re,io
import requests
from curl_cffi import requests as cr
import pandas as pd
B=Path(__file__).parent;R=B/'raw';R.mkdir(exist_ok=True)
PREV=B.parents[1]/'experimentos'/'experimento_ligas_2026-11-27'
FIELDS=['minutesPlayed','goals','assists','yellowCards','redCards','tackles','fouls']
logs=[];lock=threading.Lock()
def get(url,name,params=None,browser=True):
 p=R/name
 if p.exists():data=json.loads(p.read_text()) if p.suffix=='.json' else p.read_text()
 else:
  fn=cr.get if browser else requests.get;r=fn(url,params=params,timeout=35,**({'impersonate':'chrome'} if browser else {}));r.raise_for_status();p.write_bytes(r.content);data=r.json() if p.suffix=='.json' else r.text;time.sleep(.3)
 with lock:
  logs.append(dict(url=url,params=params,arquivo=str(p.relative_to(B)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),status=200));(B/'manifest.json').write_text(json.dumps(logs,ensure_ascii=False,indent=2))
 return data
seasons={tid:get(f'https://www.sofascore.com/api/v1/unique-tournament/{tid}/seasons',f'seasons_{tid}.json') for tid in [325,17]}
cached=pd.read_csv(PREV/'dados'/'sofascore_coleta.csv')
jobs=[]
for tid in [325,17]:
 for year in range(2014,2027):
  label=str(year) if tid==325 else f'{str(year)[-2:]}/{str(year+1)[-2:]}'
  s=next((s for s in seasons[tid]['seasons'] if s['year']==label or (tid==325 and year==2020 and s['year']=='20/21')),None)
  jobs.append((tid,year,s))
def audit(job):
 tid,year,s=job;league='BR' if tid==325 else 'PL';out=dict(fonte='SofaScore',liga=league,ano_inicio=year,temporada=str(year) if tid==325 else f'{year}/{str(year+1)[-2:]}')
 if s is None:return dict(out,status='temporada_nao_listada')
 try:
  base=f'https://www.sofascore.com/api/v1/unique-tournament/{tid}/season/{s["id"]}'
  standing=get(base+'/standings/total',f'{league}_{year}_standings.json')['standings'][0]['rows'];matches=sum(x['matches'] for x in standing)/2
  reuse=cached[(cached.liga==league)&cached.temporada_id.eq(s['id'])]
  if len(reuse):d=reuse.copy();origin='coleta anterior completa do mesmo dia'
  else:
   records=[];offset=0
   while True:
    data=get(base+'/statistics',f'{league}_{year}_stats_{offset}.json',{'limit':100,'offset':offset,'order':'-minutesPlayed','accumulation':'total','fields':','.join(FIELDS+['appearances','matchesStarted'])})
    part=data.get('results',[]);records.extend(dict(player_id=x['player']['id'],**{f:x.get(f) for f in FIELDS}) for x in part)
    if not part or data.get('page',0)>=data.get('pages',1):break
    offset+=100
    if offset>2500:raise ValueError('paginacao excessiva')
   d=pd.DataFrame(records,columns=['player_id']+FIELDS);origin='coleta paginada atual'
  regular=d[d.minutesPlayed.ge(900)];complete=regular[FIELDS].notna().all(axis=1)
  out.update(status='ok',temporada_id=s['id'],clubes=len(standing),partidas_tabela=matches,partidas_esperadas=len(standing)*(len(standing)-1),menor_jogos_clube=min(x['matches'] for x in standing),maior_jogos_clube=max(x['matches'] for x in standing),jogadores=len(d),ids=d.player_id.nunique(),regulares_900=len(regular),regulares_completos=int(complete.sum()),pct_completos=round(complete.mean()*100,2) if len(regular) else None,origem=origin,**{'vazios_'+f:int(regular[f].isna().sum()) for f in FIELDS})
  print(league,year,'jogadores',len(d),'regulares',len(regular),'completos',out['pct_completos'],'partidas',matches,flush=True)
  return out
 except Exception as e:
  print('FALHA',league,year,str(e)[:100],flush=True);return dict(out,status='erro',erro=str(e)[:200])
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(audit,jobs))
pd.DataFrame(results).to_csv(B/'cobertura_sofascore.csv',index=False)
# CSV snapshots: count rounds, do not equate market snapshots with match coverage.
tree=get('https://api.github.com/repos/henriquepgomide/caRtola/git/trees/HEAD','cartola_tree.json',{'recursive':1},browser=False);sha=tree['sha'];cart=[]
for year in range(2014,2027):
 paths=[x['path'] for x in tree.get('tree',[]) if x['path'].startswith(f'data/01_raw/{year}/') and x['path'].endswith('.csv')]
 rounds=sorted({int(re.search(r'rodada-(\d+)\.csv$',p)[1]) for p in paths if re.search(r'rodada-(\d+)\.csv$',p) and 1<=int(re.search(r'rodada-(\d+)\.csv$',p)[1])<=38})
 older=next((p for p in paths if p.endswith('_scouts_raw.csv')),None)
 if older:
  text=get(f'https://raw.githubusercontent.com/henriquepgomide/caRtola/{sha}/{older}',f'cartola_{year}_scouts.csv',browser=False);d=pd.read_csv(io.StringIO(text),low_memory=False);rounds=sorted(set(int(x) for x in d.Rodada.dropna() if 1<=x<=38))
 cart.append(dict(fonte='Cartola',liga='BR',ano_inicio=year,temporada=str(year),arquivos_csv=len(paths),rodadas=len(rounds),pct_rodadas=100*len(rounds)/38,rodadas_ausentes=','.join(str(x) for x in range(1,39) if x not in rounds),minutos_padronizados=False,observacao='Temporada em andamento em 2026; snapshots nao sao estatisticas finais' if year==2026 else 'Sem CSVs' if not paths else 'Snapshots de mercado ou scouts historicos; nao mede partidas completas'))
pd.DataFrame(cart).to_csv(B/'cobertura_cartola.csv',index=False)
print('COBERTURA CONCLUIDA',len(results),'temporadas SofaScore',flush=True)
