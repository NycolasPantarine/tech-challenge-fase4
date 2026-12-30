# Observabilidade (Bloco 4, parte 4a)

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

## Limitações

- A janela é memória do processo: reiniciar a API a esvazia, e os contadores do Prometheus recomeçam
  (o Prometheus trata reinício de contador corretamente; a janela, não).
- Uma única instância (um worker) por design: a janela não é compartilhada entre processos.
- O desempenho de controle é medido na `production_clean` na subida do serviço, então os dados processados
  precisam estar disponíveis para a API.
