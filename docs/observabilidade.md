# Observabilidade (Bloco 4, partes 4a e 4b)

Implementação: `src/credito/{observability,metrics,alerts,monitor}.py`. Limiares em `src/credito/config.py`.
Esta parte não depende de Docker nem da API; a API (4b) e a pilha Prometheus + Grafana (4c) consomem estes módulos.

## Logs estruturados

Uma linha JSON por evento, via `logging` da biblioteca padrão (`credito.observability`).

| Campo | Conteúdo |
|---|---|
| `ts` | UTC, ISO 8601, milissegundos |
| `level`, `logger`, `event` | Nível, `credito` e o nome do evento (`batch_scored`, `alert_changed`...) |
| demais | Só agregados: `request_id`, `n_rows`, `contract_status`, `latency_ms`, `rule`, `active`... |

**Privacidade por construção.** `log_event` recusa (`SensitiveLogFieldError`) qualquer campo cujo nome seja
uma coluna do dataset (inclusive `ID`), e qualquer `DataFrame`, `Series` ou `ndarray`. Não depende de
disciplina de quem escreve o log. Exceções saem como `Tipo: mensagem`, sem traceback (que pode carregar
valores). Isso sustenta a seção de LGPD (Bloco 5).

## Métricas (Prometheus, `credito.metrics`)

| Medidor | Tipo | O que diz |
|---|---|---|
| `credito_requests_total{endpoint,status}` | contador | Requisições |
| `credito_contract_batches_total{contract_status}` | contador | Lotes por resultado do contrato |
| `credito_rows_total{outcome}` | contador | Linhas: `scored`, `quarantined`, `rejected` |
| `credito_request_latency_seconds{endpoint}` | histograma | Latência |
| `credito_score` | histograma | Distribuição do score |
| `credito_drift_psi{feature}` | medidor | PSI por variável, janela x referência |
| `credito_drift_features{level}` | medidor | Nº de variáveis `alto`, `moderado`, `estavel` |
| `credito_drift_tests_significant`, `credito_drift_domain_auc`, `credito_drift_score_psi` | medidor | Sinais de drift da janela |
| `credito_performance_auc`, `credito_performance_auc_drop` | medidor | Desempenho com rótulo, queda vs controle |
| `credito_alert_active{rule}` | medidor | 1 se a regra está ativa |

Registro próprio (não o global do `prometheus_client`): testável e sem colisão de nomes.
Medidores de drift e desempenho valem **NaN** (sem dado), nunca 0: um AUC de domínio igual a 0 seria lido
como medição. Se a janela encolhe abaixo do mínimo, os valores antigos são apagados em vez de ficarem
parecendo atuais.

## Alertas: fonte única de limiares

As regras vivem em `credito.alerts` (Python testado). O Prometheus **não repete limiares**: reage apenas a
`credito_alert_active == 1`.

| Regra | Dispara quando | Observação |
|---|---|---|
| `drift_alto` | 2 ou mais variáveis com PSI ≥ 0,25 | Só avalia com janela ≥ 500 linhas |
| `queda_auc` | AUC cai > 0,03 vs controle **e** fica abaixo do IC95 do controle | Exige rótulos (≥ 500 casados) |
| `lote_bloqueado` | Algum dos últimos 10 lotes foi `BLOCKED` pelo contrato | Fica ativo por 10 lotes (histerese); quarentena sozinha não dispara |

Cada mudança de estado gera um log `alert_changed` (WARNING ao ativar, INFO ao desativar), uma vez por
transição.

## Monitor de janela (`credito.monitor`)

Janela deslizante de 2.000 linhas pontuadas, em memória. Avalia sob demanda: PSI e testes por variável,
classificador de domínio, PSI do score e, se houver rótulos casados, AUC com IC95. Lote `BLOCKED` conta no
alerta do contrato, mas **nunca entra na janela**, mesmo que venha com scores. Rótulos chegam depois
(`observe_labels`, indexados por `ID`) e são deduplicados.

## Resultado nos cenários reais (`tests/test_monitor_scenarios.py`)

| Cenário | `drift_alto` | `queda_auc` |
|---|---|---|
| controle | não | não |
| covariate_forte | **sim** | não |
| conceito | não | **sim** |
| conceito, sem rótulos | não | não (invisível sem rótulo) |
| unidade_errada | **sim** | não |
| crise | **sim** | **sim** |

## API de scoring (`credito.api`, parte 4b)

Subida: `poetry run uvicorn credito.api:build_app --factory --port 8000`. A versão do modelo é
`<modelo>-<12 primeiros hex do SHA-256 do .joblib>`, então trocar o arquivo muda a versão exposta.

| Endpoint | Função |
|---|---|
| `GET /health` | `{"status","model_version"}` |
| `GET /metrics` | formato texto do Prometheus |
| `POST /predict` | `{"rows":[...]}` com 1 a 5.000 linhas; valida o contrato, pontua e alimenta o monitor |
| `POST /labels` | `{"labels":[{"id","default"}]}`; rótulos chegam depois, indexados por `ID` |
| `POST /monitor/evaluate` | roda o monitor, publica as métricas e devolve resumo de drift, desempenho e alertas |

Comportamento de `/predict`:

- **BLOCKED** devolve 422 com `request_id`, `contract_status`, `block_reasons` e, por violação, apenas
  camada, coluna, regra e contagem. Os `examples` do relatório carregam valores reais e **nunca** saem pela API.
- **PASSED / PASSED_WITH_QUARANTINE** devolve 200 com `predictions` (`id`, `score` com 6 casas e
  `default_predicted = score >= limiar`; empate conta como inadimplente) e os IDs em quarentena.
- Corpo acima de 5 MB gera 413; validação do FastAPI (422) devolve só `loc` e `type`, sem eco da entrada;
  qualquer exceção vira `{"error":"internal_error","request_id"}`, e o log guarda só o tipo da exceção.
- Todo pedido recebe `X-Request-ID` (aparece nos logs), e o rótulo `endpoint` das métricas é o *template*
  da rota (`unmatched` para rotas inexistentes), para a cardinalidade não crescer com URLs arbitrárias.
- Sem autenticação por decisão de escopo: a API é para rede privada e o Compose (4c) publica só em `127.0.0.1`.

### Tamanho do lote e regra de categorias não documentadas

A regra de lote "categorias não documentadas ≤ 0,5%" é uma taxa, e a taxa oscila mais em lotes pequenos.
No cenário `covariate_forte`, um pedaço de 500 linhas teve 3 linhas com `MARRIAGE` não documentado
(0,60%) e foi bloqueado, enquanto os mesmos dados em pedaços de 1.000 linhas passam. O limite não foi
alterado para fazer o teste passar: o replay e os testes enviam 1.000 linhas por pedido, e a sensibilidade
ao tamanho do lote fica registrada como limitação conhecida da regra.

## Replay de produção (`scripts/replay_production.py`)

Com a API no ar e `data/simulated/*.csv` gerado por `run_drift_simulation.py`, envia cada cenário em
pedaços de 1.000 linhas (sem `default`), depois os rótulos, e confere os alertas ativos. Termina com
código 1 se algum divergir. O cenário `bloqueado` (300 linhas com `AGE=5`) roda por último: lote
bloqueado não entra na janela, então os alertas anteriores permanecem e só `lote_bloqueado` é acrescentado.
Os alertas da API reproduzem a tabela acima, agora ponta a ponta (HTTP, JSON, contrato, modelo, monitor).

## Limitações

- A janela é memória do processo: reiniciar a API a esvazia, e os contadores do Prometheus recomeçam
  (o Prometheus trata reinício de contador corretamente; a janela, não).
- Uma única instância (um worker) por design: a janela não é compartilhada entre processos.
- O desempenho de controle é medido na `production_clean` na subida do serviço, então os dados processados
  precisam estar disponíveis para a API.
