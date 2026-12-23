# Decisões técnicas

Registro das decisões e do motivo de cada uma. Atualizado ao fim de cada bloco.

| # | Decisão | Motivo | Bloco |
|---|---|---|---|
| 1 | Python 3.12 fixado (`>=3.12,<3.13`) | scikit-learn e XGBoost atuais exigem 3.12 ou superior; a mesma versão local e no CI | 0 |
| 2 | Poetry para dependências | Mesmo padrão das fases anteriores; `poetry.lock` versionado | 0 |
| 3 | ruff (lint e formato) e pytest | Padrão das fases anteriores | 0 |
| 4 | `.gitignore` com padrões ancorados na raiz | Evita o erro da fase 2, em que `models/` bloqueou `src/models/` | 0 |
| 5 | Material do curso fora do repositório | Os PDFs têm marca d'água com dados pessoais do aluno | 0 |
| 6 | Dataset UCI Default of Credit Card Clients | 30.000 registros, licença CC BY 4.0, tem sexo e idade para análise de viés; não tem renda | 1 (a confirmar) |
| 7 | Pandera para contratos de dados | Opção aceita pelo enunciado; regras em código Python, testáveis | 2 (a confirmar) |
| 8 | Evidently para drift | Citado no enunciado e no critério de nota; versão travada no lock | 3 (a confirmar) |
