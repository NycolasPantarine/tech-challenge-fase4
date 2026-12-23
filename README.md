# Tech Challenge Fase 4: sustentação de um modelo de credit scoring

PosTech FIAP, Machine Learning Engineering (10MLET), Fase 4: Model Monitoring and Security.
Autor: Nycolas Pantarine Ortiz Barbosa (RM 374968). Trabalho individual.

> **Em construção.** Cada bloco preenche suas seções. O que ainda não existe está marcado como pendente.
> Progresso em [`docs/roadmap.md`](docs/roadmap.md) e decisões em [`docs/decisoes_tecnicas.md`](docs/decisoes_tecnicas.md).

## 1. Contexto

Uma fintech de concessão de crédito tem um modelo de Credit Scoring em produção. Com mudanças na economia, há suspeita de degradação silenciosa. Este projeto constrói a camada de sustentação e confiabilidade: contratos de qualidade de dados, simulação e detecção de drift, observabilidade e governança com LGPD.

_Pendente: resumo da solução e dos resultados._

## 2. Requisitos do enunciado e onde estão no repositório

| Requisito | Onde | Situação |
|---|---|---|
| Pipeline de validação de dados (data contracts) | _Bloco 2_ | Pendente |
| Scripts de simulação e detecção estatística de drift | _Bloco 3_ | Pendente |
| Dashboards ou relatórios HTML comprovando o monitoramento | _Blocos 3 e 4_ | Pendente |
| Governança consolidada no README | Seção 7 | Pendente |
| Histórico de commits semântico | `git log` | Em andamento |
| Referência separada de produção | _Bloco 1_ | Pendente |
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

O projeto deve ficar fora do OneDrive (por exemplo, `C:\dev\tech-challenge-fase4`). Caminhos com acento quebram a criação do `.venv` no Windows.

## 7. Governança, LGPD e causalidade (15%)

_Pendente (Bloco 5): dados pessoais, base legal, retenção, viés e análise causal._

## 8. Limitações

_Pendente._

## 9. Vídeo STAR (15%)

_Pendente: link do vídeo._

## 10. Uso de IA no desenvolvimento

Este projeto foi desenvolvido com apoio do Claude (Anthropic). As decisões técnicas, a execução e a validação dos resultados foram feitas e conferidas pelo autor, e os commits com colaboração de IA trazem o trailer `Co-Authored-By`.

## 11. Fontes e créditos

- Dataset: Yeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H (licença CC BY 4.0).
