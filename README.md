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
| Pipeline de validação de dados (data contracts) | _Bloco 2_ | Pendente |
| Scripts de simulação e detecção estatística de drift | _Bloco 3_ | Pendente |
| Dashboards ou relatórios HTML comprovando o monitoramento | _Blocos 3 e 4_ | Pendente |
| Governança consolidada no README | Seção 7 | Pendente |
| Histórico de commits semântico | `git log` | Em andamento |
| Referência separada de produção | `src/credito/data.py`, `scripts/prepare_data.py` | Feito (Bloco 1) |
| Pelo menos 3 regras rígidas de qualidade | _Bloco 2_ | Pendente |
| Relatório estatístico de mudança de distribuição (PSI ou KS) | _Bloco 3_ | Pendente |
| Plano de privacidade (LGPD) | Seção 7 | Pendente |
| Vídeo STAR de até 5 minutos | Seção 9 | Pendente |

## 3. Validação de dados (25%)

_Pendente (Bloco 2)._

## 4. Detecção de drift (25%)

_Pendente (Bloco 3)._

## 5. Observabilidade e logs (20%)

_Pendente (Bloco 4)._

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

Os testes que usam o arquivo real da UCI são pulados automaticamente se `data/raw/` estiver vazio (é o caso do CI).

O projeto deve ficar fora do OneDrive (por exemplo, `C:\dev\tech-challenge-fase4`). Caminhos com acento quebram a criação do `.venv` no Windows.

## 7. Governança, LGPD e causalidade (15%)

_Pendente (Bloco 5): dados pessoais, base legal, retenção, viés e análise causal._

## 8. Limitações

Registradas até o Bloco 1 (a lista será completada):

- **Sem ordem temporal:** o dataset não traz data, então a divisão é aleatória e não um corte por período. Drift e concept drift serão **simulados** (Bloco 3), não observados.
- **Contexto antigo e específico:** dados de um banco de Taiwan de 2005. Não representam o mercado brasileiro atual.
- **Sem renda:** `LIMIT_BAL` é o limite de crédito, não a renda do cliente.
- **Qualidade da fonte:** há categorias não documentadas (`EDUCATION` 0, 5 e 6; `MARRIAGE` 0; `PAY_*` com -2 e 0). Elas são agrupadas em "outros" na limpeza (`src/credito/preprocess.py`).
- **Proxies do atributo protegido:** retirar `SEX` do modelo não elimina o risco de viés indireto (por exemplo via `MARRIAGE`, `EDUCATION`, `AGE`). A auditoria fica para o Bloco 5.

## 9. Vídeo STAR (15%)

_Pendente: link do vídeo._

## 10. Uso de IA no desenvolvimento

Este projeto foi desenvolvido com apoio do Claude (Anthropic). As decisões técnicas, a execução e a validação dos resultados foram feitas e conferidas pelo autor, e os commits com colaboração de IA trazem o trailer `Co-Authored-By`.

## 11. Fontes e créditos

- Dataset: Yeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H (licença CC BY 4.0).
