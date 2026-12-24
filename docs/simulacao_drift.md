# Simulação e detecção de drift (v1)

Implementação: `src/credito/{drift,simulation,performance,drift_scenarios,drift_reporting,evidently_reports}.py`.
Evidência executável: `scripts/run_drift_simulation.py` (JSON e HTML por cenário em `reports/drift/`) e
`scripts/run_evidently_reports.py` (3 relatórios em `reports/evidently/`). Parâmetros em `src/credito/config.py`.

## Princípio: hipótese antes do resultado

Cada cenário declara, **antes de rodar**, o que o monitoramento deve (e não deve) enxergar
(`src/credito/drift_scenarios.py`). O script confronta e sai com código 1 se qualquer expectativa
falhar, e `tests/test_drift_scenarios.py` transforma cada expectativa em um teste. Os parâmetros
foram calibrados nos dados reais **uma vez** (intensidades), e os limiares de decisão (PSI 0,10 e
0,25, alfa, efeito mínimo) vieram das aulas e da literatura, não da calibração.

## Detectores

| Detector | O que enxerga | O que NÃO enxerga |
|---|---|---|
| PSI por variável (0,10 moderado, 0,25 alto) | Mudança de distribuição de uma coluna | Mudança só na relação entre colunas; concept drift |
| KS (numéricas) e qui-quadrado + V de Cramér (nominais) | Mudança de distribuição, com significância | Idem; com n grande tudo vira "significativo" (por isso Bonferroni e efeito mínimo) |
| Classificador de domínio (AUC) | Mudança **multivariada** (referência x produção distinguíveis) | Concept drift |
| PSI do score do modelo | Efeito do drift de X na saída do modelo, **sem rótulo** | Concept drift puro |
| AUC com IC95 (bootstrap) e alerta | Concept drift e perda real de desempenho | Exige rótulo (chega com atraso em produção) |
| Contrato de dados (Bloco 2) | Formato, faixas, categorias | Drift dentro das faixas válidas |

Detalhes do PSI: variáveis discretas (até 12 valores distintos) usam um compartimento por valor,
incluindo valores novos da produção; contínuas usam decis da referência; proporções com piso de 1e-4
para o logaritmo não explodir.

Regra do alerta de desempenho: queda de AUC > 0,03 em relação ao controle **e** AUC abaixo do limite
inferior do IC95 do controle (bootstrap, 500 reamostragens). A segunda condição evita alarme por ruído.

## Ruído de fundo medido (dados reais)

Referência x `production_clean` (sem alteração): PSI máximo da ordem de 0,004; 0 de 23 testes disparados;
AUC do classificador de domínio 0,519 (acaso = 0,5).

## Cenários

Valores medidos na máquina do autor (Windows); o AUC varia na terceira casa entre sistemas.

Fonte: `production_drift_source` (4.500 linhas nunca vistas no treino), exceto o controle
(`production_clean`).

| Cenário | Como é gerado | Observado |
|---|---|---|
| `controle` | Sem alteração | 0 alarmes; AUC 0,777 (IC95 em `reports/drift/controle.json`) |
| `covariate_leve` | Reamostragem ponderada (força 0,4) a favor de atrasos e limites baixos | `PAY_1` PSI 0,14; 3 moderadas; 14 testes; domínio 0,58; **sem** alerta |
| `covariate_forte` | Mesma, força 1,2 | 4 altas, 9 moderadas; `PAY_1` 0,48; domínio 0,65; AUC 0,791: **não caiu** |
| `conceito` | X intacto; regra de rótulos (veja abaixo) | PSI máx. 0,004; 0 testes; domínio 0,49; AUC 0,685: **alerta** |
| `unidade_errada` | `BILL_AMT1..6` ÷ 100 | Passa no contrato; 6 PSI > 5; domínio 0,999; AUC 0,767: sem alerta |
| `crise` | `covariate_forte` + regra de rótulos | 4 altas; domínio 0,66; AUC 0,708: **alerta** |

### Por que reamostragem ponderada e não editar valores

Editar `PAY_1` mantendo o rótulo original quebraria a relação variável → resposta, e a queda de AUC
seria artefato da simulação. A reamostragem ponderada sem reposição mantém linhas e rótulos reais
(P(y|X) preservado), IDs únicos e valores dentro do contrato. É o covariate shift em estado puro.

### Concept drift (SIMULADO)

O dataset não tem datas, então nenhum concept drift real é observável. A regra é explícita:
inadimplentes com `PAY_1 >= 1` passam a regularizados com probabilidade 0,25 (renegociação em massa);
adimplentes com `PAY_1 <= 0` passam a inadimplentes com probabilidade 0,05 (choque econômico).
Calibração: 0,45 e 0,10 derrubavam o AUC para 0,61, severo demais para ser crível; 0,25 e 0,05
dão AUC 0,685 (queda de ~0,09).

## Lições que os resultados sustentam

1. **Drift detectado não é queda de desempenho.** No `covariate_forte` quatro variáveis passam de
   PSI 0,25 e o AUC não cai (o recall até sobe, porque a população ficou mais arriscada). Alertar
   por drift sem olhar desempenho gera ruído; olhar só desempenho chega tarde.
2. **Concept drift é invisível aos testes de distribuição.** No `conceito` todos os detectores de X
   ficam no ruído de fundo; só o AUC com rótulo alerta. É o motivo de existir o monitoramento de
   desempenho, apesar do atraso dos rótulos.
3. **O contrato não substitui o monitoramento, e vice-versa.** `unidade_errada` passa no contrato
   (faturas inteiras e plausíveis), quase não afeta o AUC (as faturas têm pouca importância no
   modelo) e é pego de forma inequívoca pelos detectores de drift.
4. **Divergência com o Evidently.** O Evidently marca 75% das colunas no `covariate_forte` contra
   13 de 23 (56%) com PSI ≥ 0,10 pela regra deste projeto: métodos e limiares diferentes
   (Wasserstein normalizado e Jensen-Shannon com limiar 0,1). As conclusões coincidem nos três
   cenários versionados e no controle (0%); os números não, e isso é esperado.

## Limitações

- Concept drift e a magnitude dos choques são sintéticos.
- A referência (21.000 linhas) inclui as linhas de treino do modelo; o PSI do score compara a
  produção com essa distribuição, não só com a validação.
- Os cenários `*_leve`/`*_forte` têm 2.500 linhas (a fonte tem 4.500); o IC de AUC é mais largo.
- XGBoost não é idêntico entre sistemas operacionais: AUC e PSI do score variam na terceira casa
  entre Windows e Linux; as expectativas têm folga para isso.
