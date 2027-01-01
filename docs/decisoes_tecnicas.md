# Decisões técnicas

Registro das decisões e do motivo de cada uma. Atualizado ao fim de cada bloco.

| # | Decisão | Motivo | Bloco |
|---|---|---|---|
| 1 | Python 3.12 fixado (`>=3.12,<3.13`) | scikit-learn e XGBoost atuais exigem 3.12 ou superior; a mesma versão local e no CI | 0 |
| 2 | Poetry para dependências | Mesmo padrão das fases anteriores; `poetry.lock` versionado | 0 |
| 3 | ruff (lint e formato) e pytest | Padrão das fases anteriores | 0 |
| 4 | `.gitignore` com padrões ancorados na raiz | Evita o erro da fase 2, em que `models/` bloqueou `src/models/` | 0 |
| 5 | Material do curso fora do repositório | Os PDFs têm marca d'água com dados pessoais do aluno | 0 |
| 6 | Dataset UCI Default of Credit Card Clients | 30.000 registros, licença CC BY 4.0, tem sexo e idade para análise de viés; não tem renda | 1 |
| 7 | Pandera para contratos de dados | Opção aceita pelo enunciado; regras em código Python, testáveis | 2 (a confirmar) |
| 8 | Evidently para drift | Citado no enunciado e no critério de nota; versão travada no lock | 3 (a confirmar) |
| 9 | Divisão 70/15/15 aleatória estratificada, semente 42, tamanhos inteiros | Referência, produção limpa (controle do detector e teste final) e produção a degradar. `test_size=0.30` gerava 20.999 por erro de ponto flutuante | 1 |
| 10 | Dois modelos (regressão logística e XGBoost), escolha por AUC de validação | Linha de base simples para comparar; o ganho do XGBoost é medido, não presumido | 1 |
| 11 | `SEX` fora das variáveis do modelo, mantido no dataset | Atributo protegido; fica disponível para auditoria de viés (Bloco 5) | 1 |
| 12 | Categorias não documentadas agrupadas em "outros" | `EDUCATION` 0/5/6 e `MARRIAGE` 0 aparecem no arquivo real sem definição na fonte | 1 |
| 13 | Registros com valores iguais (35, IDs distintos) mantidos | São clientes distintos; remover alteraria a base sem evidência de erro | 1 |
| 14 | Limiar de decisão = KS máximo na validação | Escolha objetiva e reproduzível para monitorar; limiar de negócio exigiria custo de erro | 1 |
| 15 | `xgboost-cpu` em vez de `xgboost` | O pacote padrão puxa bibliotecas NVIDIA de GPU, grandes e desnecessárias aqui | 1 |
| 16 | Leitura do `.xls` com `python-calamine` | O pandas avisou que o motor `xlrd` será removido; resultado idêntico conferido por hash | 1 |
| 17 | Dados e modelo gerados não são versionados; `download_data.py` confere SHA-256 | Reproduzíveis por script; evita versionar binário (pickle) e dados brutos | 1 |
| 18 | Métricas de referência são as da máquina do autor (Windows) | O XGBoost varia levemente entre sistemas (AUC de teste 0,779 no Linux, 0,777 no Windows); os testes não fixam métricas exatas | 1 |
| 19 | Pandera com `DataFrameSchema` montado por código, `strict` e sem coerção de tipos | Falhar de forma ruidosa quando um tipo muda; esquema derivado da configuração, sem repetir 25 colunas | 2 |
| 20 | Política em camadas: estrutural e lote bloqueiam; linha vai para quarentena até 1% | Um erro isolado não deve derrubar o lote, mas taxa alta indica problema a montante. O 1% é julgamento de engenharia, ajustável | 2 |
| 21 | Categorias não documentadas aceitas no domínio, com limite de proporção (3% e 0,5%) | Existem na base de treino (1,2% e 0,2%); rejeitá-las barraria a própria referência. O limite pega um aumento anormal | 2 |
| 22 | Dois contratos: ingestão (sem `default`) e rotulado (com `default`) | O rótulo chega com atraso em produção; `default` em lote de ingestão é vazamento | 2 |
| 23 | `AGE` válida de 18 a 100, mesmo com a referência indo de 21 a 75 | Regra de negócio (maioridade); faixa estreita barraria cliente legítimo | 2 |
| 24 | Quarentena em `data/quarantine/` (fora do git); relatórios JSON e HTML versionados | Padrão dead letter das aulas; evidência versionada, dados não | 2 |
| 25 | Sem regras de consistência entre campos inventadas | Não há relação determinística conhecida entre faturas e pagamentos nesta base; regra sem fundamento geraria falso bloqueio | 2 |
| 26 | `pandas` travado em `>=2.3,<3` | O Evidently 0.7.23 não importa com pandas 3.1 (`ImportError: infer_dtype_from_object`); com pandas 2.3.3 os dados processados saem idênticos (hash conferido) | 3 |
| 27 | Evidently pela API 0.7 (`from evidently import Report`, `evidently.presets`) | Os exemplos das aulas usam `evidently.metric_preset`, que não existe nesta versão; o conceito é o mesmo, só muda o import | 3 |
| 28 | PSI: 0,10 moderado e 0,25 alto | As aulas citam 0,25 como alto, e um exemplo usa 0,2; adotado 0,25 (convenção mais citada), documentado | 3 |
| 29 | PSI discreto por valor (incluindo valor novo) e contínuo por decis da referência, piso 1e-4 | Categoria nova na produção precisa elevar o PSI; piso evita log de zero | 3 |
| 30 | KS e qui-quadrado com Bonferroni (0,05/23) e efeito mínimo 0,05 | Com n grande qualquer diferença tem p pequeno; sem as duas travas haveria falso alarme (cada trava tem um teste que falha se removida) | 3 |
| 31 | Covariate shift por reamostragem ponderada sem reposição, sem editar valores | Mantém linhas e rótulos reais, então P(y\|X) fica intacto; editar valores criaria queda de AUC artificial | 3 |
| 32 | Concept drift simulado (regra explícita, 0,25 e 0,05) e declarado como tal | O dataset não tem datas; 0,45 e 0,10 derrubavam o AUC a 0,61, irreal | 3 |
| 33 | Alerta de desempenho: queda de AUC > 0,03 e abaixo do IC95 do controle (bootstrap 500) | Evita alarme por ruído amostral; o 0,03 é julgamento de engenharia, ajustável | 3 |
| 34 | Expectativas dos cenários declaradas em código antes de rodar; script e testes falham se divergirem | O detector é confrontado com hipóteses, não ajustado até dar certo | 3 |
| 35 | Classificador de domínio (HistGradientBoosting, 5 dobras) como detector multivariado | Pega mudança conjunta que PSI e KS por coluna não veem (ruído de fundo medido: 0,52) | 3 |
| 36 | Relatórios Evidently de 3 cenários versionados (~5 MB cada); hooks de pre-commit ignoram `reports/evidently/` e `.gitattributes` os marca `-text` | O enunciado pede relatórios HTML no repositório; o limite de 2 MB do hook e a correção de fim de linha alterariam ou barrariam os arquivos | 3 |
| 37 | `evidently` movido para o grupo `reports`; dependências principais ficam só com o que roda em produção | O Evidently só gera relatórios; mantê-lo no grupo principal engordaria a imagem Docker da API | 4 |
| 38 | Logs JSON com `logging` padrão e formatador próprio (sem structlog); `log_event` recusa colunas do dataset, tabelas e vetores | Sem dependência nova; privacidade garantida em código, não por convenção | 4 |
| 39 | Medidores de drift e desempenho valem NaN sem dado e são limpos quando a janela encolhe | Um 0 seria lido como medição real (AUC de domínio 0); valor antigo pareceria atual | 4 |
| 40 | Alertas calculados em Python (`alerts.py`); o Prometheus só reage a `credito_alert_active` | Limiar em um único lugar, testado; evita regra do Prometheus divergir do código | 4 |
| 41 | Janela do monitor de 2.000 linhas, mínimo de 500 para avaliar, em memória | PSI e KS com poucas linhas são ruidosos; o mínimo evita alarme falso no início. Reiniciar esvazia a janela (documentado) | 4 |
| 42 | Lote bloqueado conta no alerta do contrato mas nunca entra na janela | Dado que o contrato barrou não deve contaminar a medição de drift | 4 |
| 43 | `lote_bloqueado` permanece ativo por 10 lotes (histerese) | Evita o alerta piscar a cada lote bom depois de um bloqueio; um problema a montante costuma durar | 4 |
| 44 | API FastAPI sem autenticação, para rede privada; Compose publica só em `127.0.0.1` | Autenticação real exige gestão de segredos fora do escopo; a exposição é limitada pela rede | 4 |
| 45 | Resposta de lote bloqueado sem `examples`; erros internos opacos; 422 do FastAPI sem eco da entrada | Os exemplos do relatório e as mensagens de exceção carregam valores reais (LGPD por construção) | 4 |
| 46 | Rótulo `endpoint` das métricas é o template da rota (`unmatched` se não existir) | URLs arbitrárias criariam séries sem limite no Prometheus | 4 |
| 47 | Contadores de lotes e linhas criados em 0 na subida | Série ausente quebra `rate()` e painéis até o primeiro evento | 4 |
| 48 | Replay e testes enviam lotes de 1.000 linhas; regra de 0,5% de categorias não documentadas mantida | Com 500 linhas, 3 casos (0,6%) bloqueiam dados limpos; a regra é taxa e oscila em lote pequeno. Limitação documentada, limite intacto | 4 |
| 49 | Replay compara `lote_bloqueado` com o estado anterior, não com conjunto fixo | Lote bloqueado não entra na janela, então drift e queda de AUC anteriores permanecem ativos | 4 |
| 50 | Imagens fixadas: `prom/prometheus:v3.13.3`, `grafana/grafana:13.3.2`, `python:3.12-slim-bookworm` (existência confirmada com `docker manifest inspect`) | `latest` quebra a reprodutibilidade; fixar torna o ambiente do vídeo e do avaliador idêntico | 4 |
| 51 | Imagem da API em dois estágios, usuário não-root, rootfs somente leitura, `cap_drop: ALL`, sem modelo nem dados dentro da imagem | Menor superfície de ataque e imagem menor; dados e modelo (reproduzíveis) montados somente leitura | 4 |
| 52 | Regra do Prometheus só em `credito_alert_active == 1`, `for: 0m`; sem Alertmanager | Limiar e histerese já estão em Python (decisão 40); notificação externa fora do escopo | 4 |
| 53 | Grafana provisionado por arquivo; senha via `.env` (ignorado) e obrigatória no Compose | Reprodutível sem cliques e sem segredo no repositório | 4 |
| 54 | Avaliação periódica do monitor a cada 60 s na API em container | O painel precisa de drift e AUC atualizados sem alguém chamar `/monitor/evaluate` | 4 |
| 55 | Testes de configuração sem Docker (versões fixas, portas só em loopback, limites, usuário, `.dockerignore`, métricas do dashboard existentes) e job `imagem` na CI | A segurança do stack é testada a cada commit; o build real é validado na CI e na máquina do autor | 4 |
| 56 | `apt` do Dockerfile aponta para `https://deb.debian.org` | No primeiro build na máquina do autor a porta 80 foi recusada (HTTPS funcionou); HTTPS funciona em qualquer rede | 4 |
| 57 | Dashboard mostra latência média por endpoint, sem curva de p95 | Com tráfego baixo `histogram_quantile` sobre `rate()` oscila: mostrou p95 de 60 s para o `/monitor/evaluate` (máximo real 10 a 15 s) e de 13 s para o `/predict` (máximo real até 250 ms). O histograma continua exportado para consulta direta | 4 |
| 58 | `OMP_NUM_THREADS=2` e `OPENBLAS_NUM_THREADS=2` no serviço `api` | O painel mostrou `/monitor/evaluate` com 20 a 50 s de média. Diagnóstico dentro do container (4 vCPUs, sem cgroup limit): com o padrão de 4 threads OpenMP o `domain_classifier_auc` levou 33 a 84 s; com 1 ou 2 threads, 3 a 5 s, na thread principal e na worker. A API chamada 3 vezes caiu de 37–39 s para 4,5–4,9 s e os 7 cenários do replay deram os mesmos alertas. Causa provável: threads OpenMP em espera ativa sem núcleo livre quando a avaliação periódica (60 s) e outra chamada rodam juntas (hipótese coerente com as medições, não isolada por experimento próprio). Alternativa descartada: `threadpool_limits` no código (é global ao processo e afetaria o `/predict` concorrente) | 4 |
