# Tech Challenge Fase 4: sustentação de um modelo de credit scoring

PosTech FIAP, Machine Learning Engineering (10MLET), Fase 4: Model Monitoring and Security.
Autor: Nycolas Pantarine Ortiz Barbosa (RM 374968). Trabalho individual.

> **Em construção.** Cada bloco preenche suas seções. O que ainda não existe está marcado como pendente.
> Progresso em [`docs/roadmap.md`](docs/roadmap.md) e decisões em [`docs/decisoes_tecnicas.md`](docs/decisoes_tecnicas.md).

## 1. Contexto

Uma fintech de concessão de crédito tem um modelo de Credit Scoring em produção. Com mudanças na economia, há suspeita de degradação silenciosa. Este projeto constrói a camada de sustentação e confiabilidade: contratos de qualidade de dados, simulação e detecção de drift, observabilidade e governança com LGPD.

_Pendente: resumo final da solução e dos resultados._

### Dados e modelo base (Bloco 1)

- **Dados:** UCI *Default of Credit Card Clients* (Yeh, 2009; CC BY 4.0). 30.000 clientes, 23 variáveis, alvo binário `default` (inadimplência no mês seguinte), taxa de 22,12%. Sem valores nulos.
- **Divisão** (aleatória, estratificada pelo alvo, semente 42): 70% **referência** (21.000), 15% **produção limpa** (4.500, sem alteração) e 15% **produção a degradar** (4.500, base da simulação de drift do Bloco 3). A referência é separada em treino (80%) e validação (20%) para o modelo.
- **Modelos comparados:** regressão logística (linha de base simples) e XGBoost. Escolha pelo AUC na validação.
- **Atributo protegido:** `SEX` fica no dataset (para auditoria de viés), mas **não entra no modelo**.
- **Resultado** (`reports/baseline_metrics.json`): o XGBoost foi escolhido (AUC de validação 0,785 contra 0,731 da regressão logística). Na produção limpa, nunca vista no treino nem na escolha do modelo: AUC 0,777, KS 0,428, PR-AUC 0,541. O XGBoost não é idêntico bit a bit entre sistemas operacionais: na mesma máquina o resultado se repete, mas entre Linux e Windows o AUC de teste variou na terceira casa (0,779 contra 0,777). Os números aqui são os da máquina do autor (Windows).
- **Limiar de decisão:** ponto de KS máximo na validação (0,225). Nele, precisão de 0,46 e recall de 0,62 na produção limpa. É um limiar de monitoramento; um limiar de negócio dependeria do custo de erro de cada lado.

## 2. Requisitos do enunciado e onde estão no repositório

| Requisito | Onde | Situação |
|---|---|---|
| Pipeline de validação de dados (data contracts) | `src/credito/contract.py`, `docs/contrato_dados.md` | Feito (Bloco 2) |
| Scripts de simulação e detecção estatística de drift | `scripts/run_drift_simulation.py`, `src/credito/{drift,simulation,performance}.py` | Feito (Bloco 3) |
| Dashboards ou relatórios HTML comprovando o monitoramento | `reports/drift/index.html`, `reports/evidently/*.html` (Bloco 3); painel de operação no Bloco 4 | Parcial |
| Governança consolidada no README | Seção 7 | Pendente |
| Histórico de commits semântico | `git log` | Em andamento |
| Referência separada de produção | `src/credito/data.py`, `scripts/prepare_data.py` | Feito (Bloco 1) |
| Pelo menos 3 regras rígidas de qualidade | `docs/contrato_dados.md` (9 regras + 2 alertas) | Feito (Bloco 2) |
| Relatório estatístico de mudança de distribuição (PSI ou KS) | `reports/drift/*.json` e `docs/simulacao_drift.md` | Feito (Bloco 3) |
| Plano de privacidade (LGPD) | Seção 7 | Pendente |
| Vídeo STAR de até 5 minutos | Seção 9 | Pendente |

## 3. Validação de dados (25%)

Contrato de dados em código (Pandera), com política de bloqueio em camadas. Especificação completa em [`docs/contrato_dados.md`](docs/contrato_dados.md).

- **Estrutural** (coluna ausente, renomeada, extra, tipo errado): bloqueia o lote inteiro.
- **Linha** (fora de domínio ou faixa, nulo, `ID` duplicado): a linha vai para quarentena; acima de 1% de linhas inválidas, bloqueia o lote inteiro.
- **Lote** (proporção de categorias não documentadas): bloqueia se passar do limite.
- **Alertas** (faixas amplas): registram no relatório e não bloqueiam.

Nove cenários reproduzíveis provam o comportamento (`scripts/run_contract_demo.py`, relatório em `reports/validation/index.html`):

| Cenário | Resultado |
|---|---|
| Lote limpo | Aprovado |
| Coluna `LIMIT_BAL` renomeada | **Bloqueado** (estrutural) |
| `AGE` passa a decimal | **Bloqueado** (estrutural) |
| 200 nulos em `AGE` | **Bloqueado** (estrutural) |
| Coluna `default` num lote de ingestão | **Bloqueado** (vazamento de rótulo) |
| 8 linhas inválidas em 4.500 | Aprovado com quarentena |
| 5% de linhas com `AGE` impossível | **Bloqueado** (taxa) |
| 8% de `EDUCATION` = 5 (valor válido no domínio) | **Bloqueado** (categorias não documentadas) |
| 10 faturas de 3 milhões | Aprovado, com alerta |

Resultados da validação nos dados reais: as três bases (referência, produção limpa e produção a degradar) **passam** nos dois modos. O alerta A2 apontou um registro real suspeito (`ID` 12526, `LIMIT_BAL` = 327.680, que é 5 × 2^16); foi mantido e fica registrado como achado da fonte.

**O contrato não detecta drift.** Uma população que muda dentro das faixas válidas passa limpa; isso é tratado na seção 4.

**Como se sabe que os testes valem:** além dos testes automatizados (cenários, bordas, e as bases reais passando), foi feito teste de mutação: afrouxar a faixa de `AGE`, a taxa de linhas inválidas ou o limite de categorias derruba os testes.

## 4. Detecção de drift (25%)

Especificação completa, com a lógica de cada detector e as limitações: [`docs/simulacao_drift.md`](docs/simulacao_drift.md).

**O que foi feito.** Seis cenários sobre dados nunca vistos no treino, cada um com o resultado esperado
**declarado em código antes de rodar**. O script falha se a realidade divergir. Os detectores são PSI e
KS/qui-quadrado por variável (com correção de Bonferroni e efeito mínimo), um classificador de
domínio (mudança multivariada), o PSI do score do modelo (sinal sem rótulo) e o AUC com IC95 por
bootstrap (único que enxerga concept drift). O Evidently gera os relatórios HTML de três cenários.

| Cenário | Variáveis com PSI alto / moderado | Domínio (AUC) | AUC do modelo | Alerta de desempenho |
|---|---|---|---|---|
| `controle` (sem alteração) | 0 / 0 | 0,52 | 0,777 | não |
| `covariate_leve` | 0 / 3 | 0,58 | 0,791 | não |
| `covariate_forte` | 4 / 9 | 0,65 | 0,791 | **não** |
| `conceito` (simulado) | 0 / 0 | 0,49 | 0,685 | **sim** |
| `unidade_errada` (passa no contrato) | 6 / 0 | 0,999 | 0,767 | não |
| `crise` (forte + conceito) | 4 / 7 | 0,66 | 0,708 | sim |

Valores medidos na máquina do autor (Windows); o AUC varia na terceira casa entre sistemas.

**Duas conclusões que contrariam a intuição, ambas medidas e testadas:**
drift detectado **não** implica queda de desempenho (`covariate_forte`), e concept drift é
**invisível** aos testes de distribuição (`conceito`: tudo no ruído de fundo, só o AUC alerta).
Por isso o monitoramento combina os dois tipos de sinal.

**Limitações assumidas.** O dataset não tem datas, então o concept drift é **simulado** por regra
explícita (`docs/simulacao_drift.md`), não observado. Os números do Evidently diferem dos do projeto
(métodos e limiares próprios), mas as conclusões coincidem.

Evidências: `reports/drift/index.html` (6 cenários, expectativas e resultado), `reports/drift/*.json`
e `reports/evidently/{covariate_forte,conceito,crise}.html`.

## 5. Observabilidade e logs (20%)

Especificação: [`docs/observabilidade.md`](docs/observabilidade.md). **Em andamento (Bloco 4).**

**Pronto (4a):** logs JSON sem dados pessoais (o código recusa campos que sejam colunas do dataset),
métricas Prometheus, três regras de alerta com fonte única em Python (`drift_alto`, `queda_auc`,
`lote_bloqueado`) e um monitor de janela deslizante. Validado com dados e modelo reais: cada alerta dispara
só no cenário em que deve (por exemplo, o concept drift só é visto pelo AUC, e só com rótulos).

**Pendente:** API de scoring (4b), pilha Docker Compose com Prometheus e Grafana (4c) e evidências com
capturas de tela e painel versionado (4d).

## 6. Como rodar do zero

Requisitos: Python 3.12 e Poetry.

```powershell
poetry install
poetry run pre-commit install
poetry run ruff check .
poetry run ruff format --check .
poetry run pytest
```

Dados e modelo base (a partir do Bloco 1):

```powershell
poetry run python scripts/download_data.py   # baixa o zip da UCI e confere o SHA-256
poetry run python scripts/prepare_data.py    # divide em referencia e producao (data/processed/)
poetry run python scripts/train_baseline.py  # treina, escolhe o modelo e grava reports/baseline_metrics.json
```

Contrato de dados (Bloco 2):

```powershell
poetry run python scripts/run_contract_demo.py                  # 9 cenarios; gera reports/validation/
poetry run python scripts/validate_batch.py caminho\lote.csv    # valida um lote (sai com codigo 1 se bloqueado)
poetry run python scripts/validate_batch.py base.csv --labeled   # lote com a coluna default
```

Drift (Bloco 3):

```powershell
poetry run python scripts/run_drift_simulation.py   # 6 cenarios; confere as expectativas; reports/drift/
poetry run python scripts/run_evidently_reports.py  # 3 relatorios HTML em reports/evidently/ (~5 MB cada)
```

Os testes que usam o arquivo real da UCI são pulados automaticamente se `data/raw/` estiver vazio (é o caso do CI).

O projeto deve ficar fora do OneDrive (por exemplo, `C:\dev\tech-challenge-fase4`). Caminhos com acento quebram a criação do `.venv` no Windows.

## 7. Governança, LGPD e causalidade (15%)

_Pendente (Bloco 5): dados pessoais, base legal, retenção, viés e análise causal._

## 8. Limitações

Registradas até o Bloco 3 (a lista será completada):

- **Sem ordem temporal:** o dataset não traz data, então a divisão é aleatória e não um corte por período. Drift e concept drift são **simulados** (Bloco 3), não observados.
- **Contexto antigo e específico:** dados de um banco de Taiwan de 2005. Não representam o mercado brasileiro atual.
- **Sem renda:** `LIMIT_BAL` é o limite de crédito, não a renda do cliente.
- **Qualidade da fonte:** há categorias não documentadas (`EDUCATION` 0, 5 e 6; `MARRIAGE` 0; `PAY_*` com -2 e 0). Elas são agrupadas em "outros" na limpeza (`src/credito/preprocess.py`).
- **Proxies do atributo protegido:** retirar `SEX` do modelo não elimina o risco de viés indireto (por exemplo via `MARRIAGE`, `EDUCATION`, `AGE`). A auditoria fica para o Bloco 5.
- **Pandas travado abaixo de 3:** o Evidently 0.7.23 não importa com pandas 3 (ver `docs/decisoes_tecnicas.md`, item 26).
- **XGBoost entre sistemas:** os números do modelo e do PSI do score variam na terceira casa entre Windows e Linux; as expectativas dos cenários têm folga para isso.

## 9. Vídeo STAR (15%)

_Pendente: link do vídeo._

## 10. Uso de IA no desenvolvimento

Este projeto foi desenvolvido com apoio do Claude (Anthropic). As decisões técnicas, a execução e a validação dos resultados foram feitas e conferidas pelo autor, e os commits com colaboração de IA trazem o trailer `Co-Authored-By`.

## 11. Fontes e créditos

- Dataset: Yeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H (licença CC BY 4.0).
