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
