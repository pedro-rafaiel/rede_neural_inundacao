import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

ARQUIVO_CSV = "base_sintetica_inundacao.csv"
COLUNA_ALVO = "risco_inundacao"

# =========================
# 1) LEITURA DO CSV
# =========================
# O arquivo tem 3 linhas antes do cabeçalho real
df = pd.read_csv(ARQUIVO_CSV, skiprows=3)

# Limpa nomes das colunas
df.columns = df.columns.str.strip()

print("Colunas encontradas:")
print(df.columns.tolist())

print("\nPrimeiras linhas:")
print(df.head())

# =========================
# 2) TRATAMENTO DAS COLUNAS NUMÉRICAS
# =========================
colunas_numericas = [
    "id_registro",
    "mes",
    "chuva_24h_mm",
    "chuva_72h_mm",
    "nivel_rio_m",
    "vazao_m3s",
    "umidade_solo_pct",
    "declividade_graus",
    "altitude_m",
    "area_bacia_km2",
    "uso_solo_urbano_pct",
    "temperatura_c",
    "risco_score",
    "risco_inundacao"
]

for col in colunas_numericas:
    if col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.replace(",", ".", regex=False)
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")

print("\nTipos após conversão:")
print(df[colunas_numericas].dtypes)

# Remove linhas sem alvo
df = df.dropna(subset=[COLUNA_ALVO])

# Converte alvo para inteiro
df[COLUNA_ALVO] = df[COLUNA_ALVO].astype(int)

print("\nDistribuição da variável alvo:")
print(df[COLUNA_ALVO].value_counts())

# =========================
# 3) DEFINIÇÃO DAS FEATURES
# =========================
features = [
    "mes",
    "chuva_24h_mm",
    "chuva_72h_mm",
    "nivel_rio_m",
    "vazao_m3s",
    "umidade_solo_pct",
    "declividade_graus",
    "altitude_m",
    "area_bacia_km2",
    "uso_solo_urbano_pct",
    "temperatura_c",
    "risco_score"
]

X = df[features].copy()
y = df[COLUNA_ALVO].copy()

# Remove linhas com valores faltantes
dados_modelo = pd.concat([X, y], axis=1).dropna()
X = dados_modelo[features]
y = dados_modelo[COLUNA_ALVO]

print(f"\nQuantidade final de linhas para o modelo: {len(dados_modelo)}")

# =========================
# 4) TREINO E TESTE
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# 5) NORMALIZAÇÃO
# =========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# 6) MODELO
# =========================
model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    max_iter=1000,
    random_state=42
)

# =========================
# 7) TREINAMENTO
# =========================
model.fit(X_train_scaled, y_train)

# =========================
# 8) PREVISÃO
# =========================
y_pred = model.predict(X_test_scaled)

# =========================
# 9) AVALIAÇÃO
# =========================
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("\n========== RESULTADOS ==========")
print(f"Acurácia: {acc:.4f}")
print("\nMatriz de confusão:")
print(cm)
print("\nRelatório de classificação:")
print(report)

# =========================
# 10) IMPORTÂNCIA APROXIMADA
# =========================
importance = abs(model.coefs_[0]).sum(axis=1)

df_importancia = pd.DataFrame({
    "Variavel": features,
    "Importancia_Aproximada": importance
}).sort_values(by="Importancia_Aproximada", ascending=False)

print("\nImportância aproximada das variáveis:")
print(df_importancia)

df_importancia.to_csv("importancia_variaveis.csv", index=False)

# =========================
# 11) MATRIZ DE CONFUSÃO
# =========================
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Matriz de Confusão - Rede Neural")
plt.tight_layout()
plt.savefig("matriz_confusao.png", dpi=300)
plt.show()

# =========================
# 12) GRÁFICO DE IMPORTÂNCIA
# =========================
plt.figure(figsize=(10, 6))
plt.barh(df_importancia["Variavel"], df_importancia["Importancia_Aproximada"])
plt.title("Importância Aproximada das Variáveis")
plt.xlabel("Soma dos pesos absolutos")
plt.ylabel("Variáveis")
plt.tight_layout()
plt.savefig("importancia_variaveis.png", dpi=300)
plt.show()

print("\nArquivos gerados:")
print("- importancia_variaveis.csv")
print("- matriz_confusao.png")
print("- importancia_variaveis.png")