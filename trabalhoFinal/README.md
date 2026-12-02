# Trabalho Final — Classificação de Posições de Jogadores de Futebol

Índice dos dados, auditorias de fontes e experimentos conduzidos para o projeto da disciplina de Ciência de Dados ([Especificação.ipynb](Especificação.ipynb)).

## Estrutura de diretórios

```text
trabalhoFinal/
├── Especificação.ipynb                          # Regras, seções obrigatórias e entregas da disciplina
├── TrabalhoFinal.ipynb                          # Notebook consolidado (6 seções, 100% offline a partir dos CSVs)
├── README.md                                    # Este índice
├── data/                                        # 16 CSVs de estatísticas da Premier League (2009/10–2026/27)
├── auditorias/                                  # Levantamento e verificação de qualidade das fontes
│   ├── auditoria_bases_2026-11-23/              # Comparação inicial de 6 repositórios (386 arquivos)
│   ├── mapa_cobertura_2026-11-27/               # Mapa histórico 2014–2026 (Cartola vs. SofaScore BR/PL)
│   └── auditoria_novas_fontes_2026-12-01/       # Auditoria dos CSVs locais em data/ e base histórica PL
└── experimentos/                                # Experimentos reprodutíveis (cada um com subpastas padronizadas)
    ├── experimento_ligas_2026-11-27/            # Piloto 3 classes (D/M/F): scripts/, dados/, resultados/, figuras/, metadados/, raw/
    └── feature_selection_importance_2026-12-01/ # 4 classes (D/M/F/G): scripts/, dados/, resultados/, figuras/, metadados/, raw/
```

## Auditorias de dados (`auditorias/`)

| Pasta | Data | Escopo | Relatório principal |
| :--- | :--- | :--- | :--- |
| `auditorias/auditoria_bases_2026-11-23/` | 23/11/2026 | Avaliação de 6 repositórios (`caRtola`, espelho 2025, SofaScore parcial 2026, Adão Duque, `leeofernandes1980`, `football-impact`). | [RELATORIO.txt](auditorias/auditoria_bases_2026-11-23/RELATORIO.txt) |
| `auditorias/mapa_cobertura_2026-11-27/` | 27/11/2026 | Cobertura temporal 2014–2026 de Cartola e API SofaScore (BR e PL); identifica janela consistente BR 2017–2025 e PL 2016/17–2025/26. | [LEITURA_DO_MAPA.txt](auditorias/mapa_cobertura_2026-11-27/LEITURA_DO_MAPA.txt) · [tabela_comparativa.csv](auditorias/mapa_cobertura_2026-11-27/tabela_comparativa.csv) |
| `auditorias/auditoria_novas_fontes_2026-12-01/` | 01/12/2026 | Qualidade dos 16 CSVs em `data/` (9.908 linhas, 116–147 colunas; faltam localmente `2016-17` e `2017-18`; `2026-27` parcial) frente à base histórica da PL. | [RELATORIO.txt](auditorias/auditoria_novas_fontes_2026-12-01/RELATORIO.txt) |

## Experimentos (`experimentos/`)

| Experimento | Data | Base e classes | Escopo e modelos | Principais métricas (F1 macro) | Relatório e contrato |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `experimentos/experimento_ligas_2026-11-27/` | 27/11/2026 | SofaScore BR 2024–2025 e PL 2023/24–2024/25 (≥900 min; 1.266 elegíveis) + Cartola 2024–2025 (560 elegíveis). **3 classes (`D/M/F`)**, 6 taxas/90 min. | 69 avaliações: holdout interno (por 90 e totais), transferência entre ligas, teste pareado, temporal e global (`Dummy`, `Logistica`, `RandomForest`). | Holdout interno SofaScore por 90: `0,646–0,746` vs. `~0,20` (`Dummy`); entre ligas: `0,670–0,733`. | [RELATORIO.txt](experimentos/experimento_ligas_2026-11-27/RELATORIO.txt) · [contrato_experimento.json](experimentos/experimento_ligas_2026-11-27/metadados/contrato_experimento.json) |
| `experimentos/feature_selection_importance_2026-12-01/` | 01/12/2026 | SofaScore BR 2024–2025 e PL 2023/24–2024/25 (≥900 min; 1.368 elegíveis). **4 classes (`D/M/F/G`)**, 9 taxas/90 min. | Treino fixo em 75% de `BR2024` (n=265); RFE 5-fold CV (regra 1 erro-padrão: 9 → 4 atributos); 28 avaliações em holdout e 3 testes externos; importância por permutação, coeficientes e árvores. | Logística 4 classes: `0,748–0,784` (9 atrib.) vs. `0,743–0,767` (4 atrib.). Apenas linha (`D/M/F`): `0,664–0,712` (9 atrib.) vs. `0,657–0,690` (4 atrib.). | [RELATORIO.txt](experimentos/feature_selection_importance_2026-12-01/RELATORIO.txt) · [contrato.json](experimentos/feature_selection_importance_2026-12-01/metadados/contrato.json) |

## Reprodução dos scripts

Usar o ambiente virtual `.venv` descrito no [README da raiz](../README.md):

- **Experimento entre ligas (`2026-11-27`)**: executar na ordem `scripts/coletar.py`, `scripts/analisar.py`, `scripts/comparar_mesmo_teste.py`, `scripts/conferir_api.py`, `scripts/relatar.py` em `experimentos/experimento_ligas_2026-11-27/`.
- **Mapa de cobertura (`2026-11-27`)**: executar `coletar_cobertura.py` e `plotar.py` em `auditorias/mapa_cobertura_2026-11-27/` (reaproveita `experimentos/experimento_ligas_2026-11-27/dados/sofascore_coleta.csv`).
- **Auditoria novas fontes PL (`2026-12-01`)**: executar `auditar.py` em `auditorias/auditoria_novas_fontes_2026-12-01/` (lê `data/*.csv`).
- **Seleção de atributos e importância (`2026-12-01`)**: executar `scripts/coletar.py`, `scripts/executar.py`, `scripts/relatar.py` em `experimentos/feature_selection_importance_2026-12-01/`.

## Status da entrega final

Os diretórios em `auditorias/` e `experimentos/` são materiais de pesquisa e experimentação controlada, agora consolidados no notebook [TrabalhoFinal.ipynb](TrabalhoFinal.ipynb). Pendências para a entrega definida em [Especificação.ipynb](Especificação.ipynb):

- [x] Notebook consolidado criado ([TrabalhoFinal.ipynb](TrabalhoFinal.ipynb)) com as 6 seções obrigatórias e execução offline a partir dos CSVs locais — **revisar, executar `Run All` no kernel `Python — UFES CD` e preencher os dados dos demais integrantes**.
- [ ] Vídeo (~5 min, graduação) ou artigo no formato SBC (~5 páginas com Trabalhos Relacionados, pós-graduação).
