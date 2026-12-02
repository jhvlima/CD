"""Coleta de pesquisa: rankings de temporada, sem depender de elencos atuais."""
from pathlib import Path
from datetime import datetime, timezone
import json, hashlib, time
import pandas as pd
import requests
from curl_cffi import requests as browser_requests

OUT=Path(__file__).resolve().parents[1]
RAW=OUT/'raw'; RAW.mkdir(exist_ok=True)
DADOS=OUT/'dados'; DADOS.mkdir(exist_ok=True)
META=OUT/'metadados'; META.mkdir(exist_ok=True)
FIELDS=['minutesPlayed','goals','assists','yellowCards','redCards','tackles','fouls','appearances','matchesStarted']
SEASONS=[('BR','2024',325,58766),('BR','2025',325,72034),('PL','2023-24',17,52186),('PL','2024-25',17,61627)]
manifest=[]
def fetch(url, name, params=None, browser=True):
    path=RAW/name
    start=datetime.now(timezone.utc).isoformat()
    if path.exists():
        data=json.loads(path.read_text()) if path.suffix=='.json' else path.read_text()
        status=200; cached=True
    else:
        fn=browser_requests.get if browser else requests.get
        options={'impersonate':'chrome'} if browser else {}
        r=fn(url,params=params,timeout=40,**options)
        status=r.status_code;cached=False
        manifest.append(dict(url=url,params=params,status=status,start=start,arquivo=str(path.relative_to(OUT))))
        (META/'manifest_coleta.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
        r.raise_for_status();path.write_bytes(r.content)
        data=r.json() if path.suffix=='.json' else r.text
        time.sleep(.3)
    manifest.append(dict(url=url,params=params,status=status,start=start,cache=cached,arquivo=str(path.relative_to(OUT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (META/'manifest_coleta.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    return data

rows=[]
for league, season, tid, sid in SEASONS:
    base=f'https://www.sofascore.com/api/v1/unique-tournament/{tid}/season/{sid}'
    fetch(base+'/standings/total',f'{league}_{season}_standings.json')
    for pos in ['D','M','F','G']:
        offset=0;seen=set()
        while True:
            params={'limit':100,'offset':offset,'order':'-minutesPlayed','accumulation':'total','fields':','.join(FIELDS),'filters':f'position.in.{pos}'}
            d=fetch(base+'/statistics',f'{league}_{season}_{pos}_{offset}.json',params)
            records=d.get('results',[])
            ids={x['player']['id'] for x in records}
            if records and ids<=seen:raise ValueError('Pagina repetida: '+str((league,season,pos,offset)))
            seen|=ids
            for x in records:
                rows.append(dict(liga=league,temporada=season,torneio_id=tid,temporada_id=sid,posicao=pos,player_id=x['player']['id'],nome=x['player']['name'],team_id=x.get('team',{}).get('id'),clube=x.get('team',{}).get('name'),**{f:x.get(f) for f in FIELDS}))
            print(league,season,pos,'offset',offset,'linhas',len(records),'pagina',d.get('page'),'de',d.get('pages'),flush=True)
            if not records or d.get('page',0)>=d.get('pages',1):break
            offset+=100
            if offset>2000:raise ValueError('Limite inesperado de paginas')
    pd.DataFrame(rows).to_csv(DADOS/'sofascore_coleta.csv',index=False)

# Fixed repository revision for Cartola CSVs, obtained once and preserved.
repo='henriquepgomide/caRtola'
info=fetch(f'https://api.github.com/repos/{repo}/commits', 'cartola_revision.json', {'per_page':1}, browser=False)
sha=info[0]['sha']
for year in [2024,2025]:
    url=f'https://raw.githubusercontent.com/{repo}/{sha}/data/01_raw/{year}/rodada-38.csv'
    fetch(url,f'cartola_{year}_rodada38.csv',browser=False)
print('COLETA CONCLUIDA',len(rows),flush=True)
