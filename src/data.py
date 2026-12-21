"""Dados: raw → silver → gold.

Rodar (na raiz do projeto):  python src/data.py

raw     data/raw/risk_credit.csv              o original do Kaggle (nunca é editado)
silver  data/silver/clientes.parquet          nomes em português + idade corrigida
gold    data/gold/clientes_features.parquet   + features de atraso, pronto para o modelo
"""

from pathlib import Path
import pandas as pd

PASTA_PROJETO = Path(__file__).resolve().parent.parent

CAMINHO_RAW = PASTA_PROJETO / "data" / "raw" / "risk_credit.csv"
CAMINHO_SILVER = PASTA_PROJETO / "data" / "silver" / "clientes.parquet"
CAMINHO_GOLD = PASTA_PROJETO / "data" / "gold" / "clientes_gold.parquet"

# Transformando os nomes das colunas
NOMES_COLUNAS = {
    "SeriousDlqin2yrs": "inadimplente_2_anos",
    "RevolvingUtilizationOfUnsecuredLines": "utilizacao_credito",
    "age": "idade",
    "NumberOfTime30-59DaysPastDueNotWorse": "atrasos_30_59_dias",
    "DebtRatio": "razao_divida",
    "MonthlyIncome": "renda_mensal",
    "NumberOfOpenCreditLinesAndLoans": "linhas_credito_abertas",
    "NumberOfTimes90DaysLate": "atrasos_90_dias",
    "NumberRealEstateLoansOrLines": "emprestimos_imobiliarios",
    "NumberOfTime60-89DaysPastDueNotWorse": "atrasos_60_89_dias",
    "NumberOfDependents": "numero_dependentes",
}

def criar_silver():
    """Padroniza os nomes e remove o que não faz sentido (idade abaixo de 18)."""

    dados = pd.read_csv(CAMINHO_RAW, index_col=0)

    # Alterando os nomes das colunas
    dados = dados.rename(columns=NOMES_COLUNAS)
    # Removendo idade que são menores que 18
    removidos = (dados["idade"] < 18).sum()
    dados = dados[dados["idade"] >= 18].reset_index(drop=True)

    print(f"Silver: {len(dados)} clientes | {removidos} removido(s) por idade abaixo de 18 anos")

    return dados

def verificar_qualidade(dados):
    """Mostra o retrato da base. Não altera nada: só informa."""

    print(f"Inadimplentes: {dados["inadimplente_2_anos"].sum()} ({dados["inadimplente_2_anos"].mean():.2%})")
    print(f"Linhas repetidas: {dados.duplicated().sum()} (mantidas: sem ID, não dá para saber se é o mesmo cliente)")

    nulos = dados.isna().mean()
    for coluna, pct in nulos[nulos > 0].items():
        print(f"Vazios em {coluna}: {pct:.2%} (preenchidos no modelo, com a mediana do treino)")

def criar_gold(silver):
    """Cria as features - total de atrasos e atrasos graves"""

    gold = silver.copy()
    gold["total_atrasos"] = gold["atrasos_30_59_dias"] + gold["atrasos_60_89_dias"] + gold["atrasos_90_dias"]
    gold["atraso_grave"] = (gold["atrasos_90_dias"] > 0).astype(int)

    print(f"Gold: {len(gold)} clientes | {gold.shape[1] -1 } features + alvo")

    return gold


def main():

    silver = criar_silver()
    verificar_qualidade(silver)
    gold = criar_gold(silver)

    silver.to_parquet(CAMINHO_SILVER, index=False)
    gold.to_parquet(CAMINHO_GOLD, index=False)

    print(f"\nSalvo: {CAMINHO_SILVER.relative_to(PASTA_PROJETO)}")
    print(f"\nSalvo: {CAMINHO_GOLD.relative_to(PASTA_PROJETO)}")


if __name__ == "__main__":
    main()