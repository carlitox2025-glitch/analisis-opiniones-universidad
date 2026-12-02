import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

try:
    stop_es = set(stopwords.words("spanish"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    stop_es = set(stopwords.words("spanish"))
  
df = pd.read_csv("dataset_opiniones.csv")

print("=== 1. EXPLORACIÓN INICIAL ===")
print(f"Total de registros: {len(df)} | Columnas: {list(df.columns)}")
print("\nValores vacíos / nulos por columna:")
print(df.isnull().sum())

df = df.dropna(subset=["comentario"]).reset_index(drop=True)

print("\nComentarios por área:")
print(df["area"].value_counts())

print("\nComentarios por polaridad de referencia:")
print(df["polaridad_referencia"].value_counts())

promedio_palabras = df["comentario"].astype(str).apply(lambda x: len(x.split())).mean()
print(f"\nPromedio de palabras por comentario: {promedio_palabras:.2f}")


stemmer = SnowballStemmer("spanish")

def limpiar_texto(texto):
    t = str(texto).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"[^a-záéíóúüñ\s]", " ", t)
    tokens = [
        stemmer.stem(tok)
        for tok in t.split()
        if tok not in stop_es and len(tok) > 2
    ]
    return " ".join(tokens)

df["texto_limpio"] = df["comentario"].apply(limpiar_texto)

print("\n=== 2. COMPARACIÓN (5 COMENTARIOS: ORIGINAL VS. LIMPIO) ===")
print(df[["id", "comentario", "texto_limpio"]].head(5).to_string(index=False))


sns.set_theme(style="whitegrid")


df_neg = df[df["polaridad_referencia"].astype(str).str.lower() == "negativa"]
vec_neg = TfidfVectorizer(ngram_range=(1, 2))
X_neg = vec_neg.fit_transform(df_neg["texto_limpio"])

top_neg = (
    pd.DataFrame({
        "termino": vec_neg.get_feature_names_out(),
        "tfidf": np.asarray(X_neg.sum(axis=0)).ravel()
    })
    .sort_values("tfidf", ascending=False)
    .head(15)
)

print("\n=== 3A. TOP 15 EN COMENTARIOS NEGATIVOS (TF-IDF) ===")
print(top_neg.to_string(index=False))

plt.figure(figsize=(10, 6))
sns.barplot(data=top_neg, x="tfidf", y="termino", color="#c0392b")
plt.title("Top 15 Términos y Bigramas en Comentarios Negativos (TF-IDF)")
plt.xlabel("Puntaje TF-IDF Acumulado")
plt.ylabel("Término / Bigrama")
plt.tight_layout()
plt.savefig("grafico_1_top_negativos.png", dpi=200)
plt.close()


areas = df["area"].unique()
fig, axes = plt.subplots(len(areas), 1, figsize=(9, 2.8 * len(areas)))
if len(areas) == 1:
    axes = [axes]

for ax, area in zip(axes, areas):
    sub = df[df["area"] == area]
    vec_a = TfidfVectorizer(ngram_range=(1, 2))
    Xa = vec_a.fit_transform(sub["texto_limpio"])
    top_a = (
        pd.DataFrame({
            "termino": vec_a.get_feature_names_out(),
            "tfidf": np.asarray(Xa.sum(axis=0)).ravel()
        })
        .sort_values("tfidf", ascending=False)
        .head(5)
    )
    sns.barplot(data=top_a, x="tfidf", y="termino", color="#2980b9", ax=ax)
    ax.set_title(f"Área: {area}")
    ax.set_xlabel("TF-IDF")
    ax.set_ylabel("")

plt.tight_layout()
plt.savefig("grafico_2_top_por_area.png", dpi=200)
plt.close()


pos_lex = {
    "claridad", "prácticos", "rápido", "amable", "excelente", "actualizados",
    "buen", "buena", "gusta", "motiva", "silenciosas", "cómodas", "intuitiva",
    "fácil", "ayudan", "mejorar", "seguro", "dinámicas", "participativas",
    "permite", "paciencia", "limpieza", "correctamente", "cumple", "puntuales"
}
neg_lex = {
    "cae", "frustrante", "falta", "faltan", "lenta", "entiendo", "responde",
    "contesta", "problemas", "pequeño", "pésima", "inestable", "demasiada",
    "poca", "retraso", "error", "deterioradas", "incómodas", "desactualizado",
    "nunca", "ruido", "interrumpe", "confusas", "contradictorias", "imposible",
    "urgente", "excesivamente", "perder", "esperando"
}
negaciones = {"no", "nunca", "nadie", "sin", "tampoco", "apenas", "ni"}

def analizar_sentimiento(texto):
    tokens = re.sub(r"[^a-záéíóúüñ\s]", " ", str(texto).lower()).split()
    puntaje = 0
    for i, tok in enumerate(tokens):
        hay_negacion = any(tokens[j] in negaciones for j in range(max(0, i - 2), i))
        if tok in pos_lex:
            puntaje += -1 if hay_negacion else 1
        elif tok in neg_lex:
            puntaje += 1 if hay_negacion else -1
    if puntaje >= 1:
        return "Positiva"
    if puntaje <= -1:
        return "Negativa"
    return "Neutra"

df["polaridad_predicha"] = df["comentario"].apply(analizar_sentimiento)

aciertos = (df["polaridad_predicha"] == df["polaridad_referencia"]).sum()
print(f"\n=== 4. ANÁLISIS DE SENTIMIENTO POR REGLAS/LÉXICO ===")
print(f"Aciertos: {aciertos}/{len(df)} ({aciertos / len(df) * 100:.1f}%)")
print("\nTabla cruzada (Referencia vs. Predicción):")
print(pd.crosstab(df["polaridad_referencia"], df["polaridad_predicha"]))

errores = df[df["polaridad_predicha"] != df["polaridad_referencia"]]
print(f"\nCasos donde el programa difiere de polaridad_referencia ({len(errores)}):")
for _, fila in errores.iterrows():
    print(
        f"- ID {fila['id']} [{fila['area']}] "
        f"Ref={fila['polaridad_referencia']} | Pred={fila['polaridad_predicha']} -> "
        f"{fila['comentario']}"
    )
