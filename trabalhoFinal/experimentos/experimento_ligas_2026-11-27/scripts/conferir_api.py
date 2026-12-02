from pathlib import Path
import json,time
import pandas as pd
from curl_cffi import requests
B=Path(__file__).resolve().parents[1];DADOS=B/'dados';d=pd.read_csv(DADOS/'sofascore_elegiveis.csv');out=[];fields=['minutesPlayed','goals','assists','yellowCards','redCards','tackles','fouls']
for league,season in [('BR','2025'),('PL','2024-25')]:
 for pos in ['D','M','F']:
  row=d[(d.liga==league)&(d.temporada==season)&(d.posicao==pos)].sort_values('minutesPlayed',ascending=False).iloc[0];pid=int(row.player_id)
  base='https://www.sofascore.com/api/v1'
  endpoints={'profile':f'{base}/player/{pid}','stats':f'{base}/player/{pid}/unique-tournament/{int(row.torneio_id)}/season/{int(row.temporada_id)}/statistics/overall'}
  results={};status={}
  for kind,url in endpoints.items():
   p=B/'raw'/f'conferencia_{league}_{season}_{pid}_{kind}.json'
   if p.exists():body=json.loads(p.read_text());status[kind]=200
   else:
    r=requests.get(url,impersonate='chrome',timeout=30);status[kind]=r.status_code
    if not r.ok:results[kind]={};continue
    p.write_bytes(r.content);body=r.json();time.sleep(.3)
   results[kind]=body
  stats=results.get('stats',{}).get('statistics',{})
  out.append(dict(liga=league,temporada=season,nome=row.nome,player_id=pid,posicao_ranking=pos,posicao_perfil_atual=results.get('profile',{}).get('player',{}).get('position'),status_perfil=status['profile'],status_estatisticas=status['stats'],campos_comparados=sum(f in stats for f in fields),divergencias=';'.join(f for f in fields if f not in stats or stats[f]!=row[f]),url_estatisticas=endpoints['stats'],url_perfil=endpoints['profile']))
print(pd.DataFrame(out).to_string(index=False));pd.DataFrame(out).to_csv(DADOS/'conferencia_individual_api.csv',index=False)
