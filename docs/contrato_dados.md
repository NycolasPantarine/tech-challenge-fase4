# Contrato de dados v1.0.0

Implementação: `src/credito/contract.py` (Pandera). Parâmetros: `src/credito/config.py`.
Evidência executável: `scripts/run_contract_demo.py` gera `reports/validation/index.html` e um JSON por cenário.

O contrato valida **estrutura e faixas**. Ele **não detecta drift**: uma população que muda dentro das faixas válidas passa limpa. Isso é papel do Bloco 3.

## Dois modos

| Modo | Quando | Colunas |
|---|---|---|
| `ingestao` | Lote novo de produção, usado para pontuar | 24 colunas, **sem** `default` |
| `rotulado` | Base com resposta conhecida (desempenho, concept drift) | 25 colunas, com `default` |

Em produção real o rótulo chega com atraso, por isso são contratos separados. Mandar `default` num lote de ingestão é bloqueado (vazamento de rótulo).

## Camadas e política de bloqueio

| Camada | Exemplos | Consequência |
|---|---|---|
| Estrutural | coluna ausente, extra ou renomeada; tipo errado (inclusive nulos, que viram decimal) | **Bloqueia o lote inteiro** |
| Linha | fora do domínio ou da faixa, nulo, `ID` duplicado | Linha vai para **quarentena**; se a taxa passar de 1%, **bloqueia o lote inteiro** |
| Lote | proporção de categorias não documentadas acima do limite | **Bloqueia o lote inteiro** |
| Alerta | fatura fora de faixa ampla, `LIMIT_BAL` fora de múltiplos de 1.000 | Só registra no relatório |

Lote bloqueado: nenhuma linha é aprovada, todas vão para `data/quarantine/` (padrão *dead letter* da aula D3 A07: guardar para análise, não descartar) e o script sai com código 1.

Sem coerção de tipos: uma coluna que muda de inteiro para texto ou decimal falha de forma ruidosa, em vez de ser convertida em silêncio.

## Regras

| # | Regra | Camada | Origem do limite |
|---|---|---|---|
| 1 | Exatamente as colunas do esquema (`strict`), tipo inteiro | Estrutural | Esquema da UCI |
| 2 | Sem nulos | Linha/estrutural | Base não tem nulos |
| 3 | `ID` ≥ 1 e único | Linha | Chave do cliente |
| 4 | `SEX` ∈ {1,2}; `EDUCATION` ∈ {0..6}; `MARRIAGE` ∈ {0..3}; `PAY_1..6` ∈ {-2..8}; `default` ∈ {0,1} | Linha | Valores observados na base |
| 5 | `LIMIT_BAL` entre 10.000 e 1.000.000 | Linha | Observado na referência |
| 6 | `AGE` entre 18 e 100 | Linha | Regra de negócio (maioridade). Referência: 21 a 75 |
| 7 | `PAY_AMT1..6` ≥ 0 | Linha | Pagamento não é negativo |
| 8 | `EDUCATION` ∈ {0,5,6} em no máximo 3% do lote; `MARRIAGE` = 0 em no máximo 0,5% | Lote | ~2,5x a taxa da referência (1,2% e 0,2%) |
| 9 | Taxa de linhas inválidas ≤ 1% | Lote | Decisão de projeto (ver decisões 20) |
| A1 | `BILL_AMT1..6` entre -500.000 e 2.000.000 | Alerta | Referência: -209.051 a 983.931 |
| A2 | `LIMIT_BAL` múltiplo de 1.000 | Alerta | Característica da base, não regra de negócio |

Faturas negativas (cerca de 2% das linhas) são créditos legítimos e **não** são erro.

## Limitações conhecidas

- Os limites 3%, 0,5% e 1% são julgamento de engenharia, baseados na base de referência, e não derivam de regra regulatória. Estão em `config.py` para ajuste.
- O `ID` único vale **dentro do lote**. Duplicidade contra lotes anteriores exigiria estado persistente, que está fora do escopo.
- Linha duplicada por `ID` põe em quarentena as duas ocorrências (não há como saber qual é a correta).
- A quarentena de poucas linhas remove registros do lote aprovado, o que pode introduzir viés de seleção. Por isso a contagem fica registrada no relatório e deve ser monitorada (Bloco 4).
