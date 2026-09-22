import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score, KFold, GridSearchCV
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

# 1) LEITURA DO CSV
df = pd.read_csv(ARQUIVO_CSV, skiprows=3)
df.columns = df.columns.str.strip()

print("Colunas encontradas no arquivo:")
print(df.columns.tolist())

# 2) TRATAMENTO DE DADOS
colunas_numericas = [
    "id_registro", "mes", "chuva_24h_mm", "chuva_72h_mm", "nivel_rio_m",
    "vazao_m3s", "umidade_solo_pct", "declividade_graus", "altitude_m",
    "area_bacia_km2", "uso_solo_urbano_pct", "temperatura_c", "risco_score"
]

for col in colunas_numericas:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.replace(",", ".", regex=False)
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=[COLUNA_ALVO])
df[COLUNA_ALVO] = df[COLUNA_ALVO].astype(int)

# 3) DEFINIÇÃO DAS FEATURES
features = [
    "mes", "chuva_24h_mm", "chuva_72h_mm", "nivel_rio_m", "vazao_m3s",
    "umidade_solo_pct", "declividade_graus", "altitude_m", "area_bacia_km2",
    "uso_solo_urbano_pct", "temperatura_c", "risco_score"
]

dados_modelo = df.dropna(subset=features + [COLUNA_ALVO]).copy()

X = dados_modelo[features]
y = dados_modelo[COLUNA_ALVO]

print(f"\nQuantidade final de registros para o modelo: {len(dados_modelo)}")
print(f"Estações monitoradas: {dados_modelo['estacao'].unique().tolist()}")

# 4) TREINO E TESTE
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5) NORMALIZAÇÃO
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_full_scaled = scaler.fit_transform(X) # Necessário para a Validação Cruzada

# 6) OTIMIZAÇÃO DE HIPERPARÂMETROS (GridSearch)
print("\nIniciando busca de hiperparâmetros (GridSearchCV)...")
param_grid = {
    'hidden_layer_sizes': [(32,), (32, 16), (64, 32)],
    'activation': ['relu', 'tanh'],
    'alpha': [0.0001, 0.001]
}

mlp_base = MLPClassifier(solver="adam", max_iter=1000, random_state=42)
grid_search = GridSearchCV(mlp_base, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train)

best_model = grid_search.best_estimator_
print(f"Melhores hiperparâmetros: {grid_search.best_params_}")

# 7) VALIDAÇÃO CRUZADA (K-Fold)
print("\nRealizando Validação Cruzada (K-Fold = 5)...")
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(best_model, X_full_scaled, y, cv=kfold, scoring='accuracy')
print(f"Acurácias no K-Fold: {cv_scores}")
print(f"Acurácia Média K-Fold: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")

# 8) PREVISÃO FINAL E AVALIAÇÃO (Teste)
y_pred = best_model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("\n========== RESULTADOS NO CONJUNTO DE TESTE ==========")
print(f"Acurácia Final: {acc:.4f}")
print("\nRelatório de classificação:")
print(report)

# 9) IMPORTÂNCIA APROXIMADA
importance = abs(best_model.coefs_[0]).sum(axis=1)
df_importancia = pd.DataFrame({
    "Variavel": features,
    "Importancia_Aproximada": importance
}).sort_values(by="Importancia_Aproximada", ascending=False)

df_importancia.to_csv("importancia_variaveis.csv", index=False)

# 10) GRÁFICOS
# Matriz de Confusão
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap=plt.cm.Blues)
plt.title("Matriz de Confusão - Rede Neural (Otimizada)")
plt.tight_layout()
plt.savefig("matriz_confusao.png", dpi=300)
plt.close()

plt.figure(figsize=(10, 6))
plt.barh(df_importancia["Variavel"], df_importancia["Importancia_Aproximada"], color='skyblue')
plt.title("Importância Aproximada das Variáveis")
plt.xlabel("Soma dos pesos absolutos")
plt.ylabel("Variáveis")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("importancia_variaveis.png", dpi=300)
plt.close()

# 11) EXPORTAÇÃO PARA O QGIS
print("\nGerando base de resultados para importação espacial (QGIS)...")

previsoes_completas = best_model.predict(X_full_scaled)

# Cria o DataFrame para o QGIS mantendo as colunas 'estacao' e 'data_registro'
df_qgis = dados_modelo.copy()
df_qgis['risco_previsto_modelo'] = previsoes_completas
df_qgis['previsao_correta'] = df_qgis['risco_previsto_modelo'] == df_qgis[COLUNA_ALVO]
df_qgis.to_csv("resultados_risco_qgis.csv", index=False, sep=";")

print("\nArquivos gerados com sucesso na pasta:")
print("- importancia_variaveis.csv")
print("- matriz_confusao.png")
print("- importancia_variaveis.png")
print("- resultados_risco_qgis.csv (Pronto para Join/União de Tabela no QGIS)")
