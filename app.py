import streamlit as st
import joblib
import pandas as pd
import numpy as np
import os

# ==========================
# 🔒 1️⃣ Proteção com senha
# ==========================
st.set_page_config(page_title="Simulador de Risco de Desligamento", page_icon="📊", layout="centered")

# Lê senha do arquivo .streamlit/secrets.toml
CORRECT_PASSWORD = st.secrets["general"]["password"]

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.markdown("### 🔒 Acesso restrito — insira a senha para continuar:")
    password_input = st.text_input("Senha", type="password")

    if st.button("Entrar"):
        if password_input == CORRECT_PASSWORD:
            st.session_state.authenticated = True
            st.success("✅ Acesso autorizado!")
        else:
            st.error("❌ Senha incorreta. Tente novamente.")
    st.stop()

# ==========================
# 2️⃣ Cabeçalho
# ==========================
st.title("📊 Simulador de Risco de Desligamento — Modelo v35")
st.caption("Desenvolvido por **L. Agra** para **Conexa Saúde** ")

# ==========================
# 3️⃣ Carregar modelo
# ==========================
caminho_modelo = "modelo_turnover_v35.pkl"

if not os.path.exists(caminho_modelo):
    st.error(f"❌ Arquivo '{caminho_modelo}' não encontrado no diretório atual.")
    st.stop()

try:
    modelo_dict = joblib.load(caminho_modelo)
    model = modelo_dict.get("model")
    iso = modelo_dict.get("iso")
    scaler = modelo_dict.get("scaler")
    colunas_modelo = modelo_dict.get("columns")

    if not all([model, iso, scaler, isinstance(colunas_modelo, list)]):
        st.error("❌ Erro: o modelo não contém as chaves esperadas (model, iso, scaler, columns).")
        st.stop()

    st.success("✅ Modelo v35 carregado com sucesso!")

except Exception as e:
    st.error(f"❌ Erro ao carregar o modelo: {e}")
    st.stop()


# ==========================
# 4️⃣ Função de previsão
# ==========================
def prever_risco(modelo_dict, salario, idade, tempo, sexo, estado, vinculo, setor, civil):
    X_cols = modelo_dict["columns"]
    scaler = modelo_dict["scaler"]
    model = modelo_dict["model"]
    iso = modelo_dict["iso"]

    perfil = pd.DataFrame(columns=X_cols).astype(float)
    perfil.loc[0] = 0.0

    # ========= Numéricas =========
    perfil.loc[0, "Salario"] = salario
    perfil.loc[0, "Salario_por_Ano"] = salario / (tempo + 0.1)
    perfil.loc[0, "Salario_Baixo"] = 1.0 if salario < 5000 else 0.0
    perfil.loc[0, "Novato"] = 1.0 if tempo < 1 else 0.0
    perfil.loc[0, "Idade"] = idade
    perfil.loc[0, "Tempo_de_Casa"] = tempo
    perfil.loc[0, "Log_Tempo_de_Casa"] = np.log1p(tempo)
    perfil.loc[0, "Razao_Tempo_Idade"] = tempo / (idade + 0.1)

    # Normalização idêntica ao treino
    tempo_min, tempo_max = 0, 12.5
    perfil.loc[0, "Tempo_Normalizado"] = (tempo - tempo_min) / (tempo_max - tempo_min)
    perfil.loc[0, "Salario_por_Tempo"] = salario / (tempo + 0.1)
    perfil.loc[0, "Idade_por_Tempo"] = idade / (tempo + 0.1)

    # ========= Medianas reais por setor =========
    medianas_setor = {
        "Produto": 9895.315, "Comercial.": 9744.8, "Tecnologia": 7700.0,
        "Jurídico": 6529.865, "Comercial": 6490.0, "Marketing": 5945.85,
        "Operações": 5924.09, "RH": 5700.65, "Financeiro": 4873.275,
        "Saúde": 4434.73, "Outros": 3500.0, "Atendimento": 2202.68,
        "Administrativo": 2100.0
    }
    perfil.loc[0, "Salario_vs_Mediana_Setor"] = salario / medianas_setor.get(setor, 6000)

    # ========= Encoding manual do setor =========
    setor_encoding = {
        "Saúde": 0.7, "Atendimento": 0.6, "Comercial": 0.55, "Tecnologia": 0.5,
        "Administrativo": 0.45, "Financeiro": 0.4, "Marketing": 0.35,
        "RH": 0.3, "Jurídico": 0.25, "Outros": 0.2,
        "Produto": 0.65, "Operações": 0.5, "Comercial.": 0.55
    }
    perfil.loc[0, "Setor_encoded"] = setor_encoding.get(setor, 0.4)

    # ========= One-hot das categorias =========
    for c in [f"Sexo_{sexo}", f"Estado Civil_{civil}",
              f"Vinculo_padronizado_{vinculo}", f"Estado_grupo_{estado}"]:
        if c in perfil.columns:
            perfil.loc[0, c] = 1.0

    perfil = perfil.reindex(columns=X_cols, fill_value=0.0)
    perfil = perfil[X_cols]

    # ========= Escalonamento =========
    num_cols_scaled = scaler.feature_names_in_
    perfil[num_cols_scaled] = scaler.transform(perfil[num_cols_scaled])

    # ========= Previsão calibrada =========
    base = model.predict_proba(perfil)[:, 1]
    prob = iso.predict(base)[0] * 0.85
    return np.clip(prob, 0, 1)


# ==========================
# 5️⃣ Entradas do usuário
# ==========================
st.subheader("📋 Preencha as informações do colaborador")

col1, col2 = st.columns(2)
with col1:
    salario = st.number_input("💰 Salário (R$)", min_value=1000, max_value=30000, value=7000, step=500)
    tempo = st.number_input("⏳ Tempo de casa (anos)", min_value=0.0, max_value=15.0, value=2.0, step=0.1)
    sexo = st.selectbox("👤 Sexo", ["Masculino", "Feminino"])
    vinculo = st.selectbox("📄 Tipo de vínculo", ["CLT", "PJ", "Estagiário", "Temporário", "Diretor"])
with col2:
    idade = st.number_input("🎂 Idade", min_value=18, max_value=70, value=30, step=1)
    civil = st.selectbox("💍 Estado civil", ["Solteiro", "Casado", "Divorciado", "Separado", "Viúvo"])
    setor = st.selectbox("🏢 Setor", [
        "Administrativo", "Comercial", "Comercial.", "Financeiro", "RH", "Saúde",
        "Marketing", "Tecnologia", "Jurídico", "Produto", "Operações", "Atendimento", "Outros"
    ])
    estado = st.selectbox("📍 Estado (agrupado)", ["SP", "RJ", "MG", "Outros"])


# ==========================
# 6️⃣ Calcular previsão
# ==========================
if st.button("🔮 Calcular Risco"):
    prob = prever_risco(modelo_dict, salario, idade, tempo, sexo, estado, vinculo, setor, civil)

    st.write("---")
    st.subheader("📈 Resultado da previsão:")

    if prob >= 0.80:
        color, icone, status = "#b91c1c", "🚨", "Alto risco"
    elif prob >= 0.55:
        color, icone, status = "#eab308", "⚖️", "Risco moderado"
    else:
        color, icone, status = "#15803d", "✅", "Risco baixo"

    st.metric(label="Probabilidade de desligamento", value=f"{prob*100:.2f}%")

    st.markdown(
        f"""
        <div style='width:100%; background:#e5e7eb; border-radius:8px;'>
            <div style='width:{prob*100:.1f}%; background:{color}; height:20px; border-radius:8px;'></div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(f"<h3 style='color:{color};'>{icone} {status}</h3>", unsafe_allow_html=True)

    st.caption("📊 Resultados baseados no modelo v35 calibrado (compressão leve 0.85×).")

    # 🩶 Mensagem elegante sobre baixa representatividade
    if prob < 0.05:
        st.info(
            "ℹ️ **Nota:** valores muito próximos de 0% indicam baixa representatividade "
            "para esse perfil no conjunto de treinamento do modelo."
        )
