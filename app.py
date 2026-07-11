
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "modeles" / "random_forest_optimise_pipeline.joblib"
CONFIG_PATH = APP_DIR / "app_config.json"


@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
    return model, config


def source_variable(transformed_name: str, raw_features: list[str]) -> str:
    core = transformed_name.split("__", 1)[1] if "__" in transformed_name else transformed_name
    if core in raw_features:
        return core

    categorical = [
        f for f in raw_features
        if f not in {
            "Latitude", "Longitude", "Age_repondant", "Instruction_repondant",
            "Taille_menage", "Enfants_moins_5ans", "Personnes_60ans_plus",
            "Personnes_activite_remuneree", "Depense_alimentation",
            "Depense_transport", "Depense_education", "Salubrite_environnement",
        }
    ]
    for var in sorted(categorical, key=len, reverse=True):
        prefix = var + "_"
        if core.startswith(prefix):
            return var
    return core


def pretty_label(name: str) -> str:
    return name.replace("_", " ")


def local_shap_explanation(model, row: np.ndarray, raw_features: list[str]) -> pd.DataFrame:
    preprocessing = model.named_steps["preprocessing"]
    estimator = model.named_steps["model"]

    transformed = preprocessing.transform(row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)

    transformed_names = [
        str(x) for x in preprocessing.get_feature_names_out(raw_features)
    ]

    explainer = shap.TreeExplainer(estimator)
    values = np.asarray(explainer.shap_values(transformed))

    if values.ndim == 3:
        class1_values = values[0, :, 1]
    elif values.ndim == 2:
        class1_values = values[0]
    else:
        raise ValueError(f"Format SHAP inattendu : {values.shape}")

    grouped: dict[str, float] = {}
    for transformed_name, contribution in zip(transformed_names, class1_values):
        source = source_variable(transformed_name, raw_features)
        grouped[source] = grouped.get(source, 0.0) + float(contribution)

    result = pd.DataFrame(
        [
            {
                "Variable": pretty_label(variable),
                "Contribution SHAP": contribution,
            }
            for variable, contribution in grouped.items()
        ]
    )
    result["Importance absolue"] = result["Contribution SHAP"].abs()
    result["Sens"] = np.where(
        result["Contribution SHAP"] >= 0,
        "Vers une probabilité d'accès plus élevée",
        "Vers une probabilité d'accès plus faible",
    )
    return result.sort_values("Importance absolue", ascending=False).head(8)


def descriptive_level(p_access: float) -> tuple[str, str]:
    if p_access < 0.30:
        return "Risque très élevé de non-accès", "🔴"
    if p_access < 0.50:
        return "Risque élevé de non-accès", "🟠"
    if p_access < 0.70:
        return "Accessibilité intermédiaire", "🟡"
    return "Accessibilité prédite favorable", "🟢"


st.set_page_config(
    page_title="Prédiction de l'accès aux soins - Kinshasa",
    page_icon="🏥",
    layout="wide",
)

model, config = load_assets()
features = config["feature_order"]
categories = config["categories"]
ranges = config["numeric_ranges"]
threshold = float(config["threshold"])

st.title("🏥 Application prédictive de l'accessibilité aux soins")
st.caption(
    "Outil de recherche et d'aide à la décision fondé sur le Pipeline Random Forest optimisé."
)

with st.sidebar:
    st.header("À propos du modèle")
    st.write("**Modèle final :** Random Forest optimisé")
    st.write("**ROC-AUC finale sur Test_20 :** 0,895")
    st.write("**Seuil de classification :** 0,50")
    st.info(
        "La cible représente une accessibilité structurelle/potentielle construite dans le cadre de l'étude. "
        "Cet outil ne constitue ni un diagnostic médical ni une décision administrative automatique."
    )

st.subheader("1. Caractéristiques du ménage")
inputs: dict[str, Any] = {}

with st.expander("📍 Localisation", expanded=True):
    c1, c2 = st.columns(2)
    with c1:
        inputs["Commune"] = st.selectbox("Commune", categories["Commune"])
        inputs["Zone_residence"] = st.selectbox(
            "Zone de résidence", categories["Zone_residence"]
        )
    with c2:
        inputs["Latitude"] = st.number_input(
            "Latitude",
            value=float(ranges["Latitude"]["default"]),
            format="%.7f",
        )
        inputs["Longitude"] = st.number_input(
            "Longitude",
            value=float(ranges["Longitude"]["default"]),
            format="%.7f",
        )

with st.expander("👥 Profil sociodémographique", expanded=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        inputs["Sexe_repondant"] = st.selectbox(
            "Sexe du répondant", categories["Sexe_repondant"]
        )
        inputs["Age_repondant"] = st.selectbox(
            "Âge du répondant", categories["Age_repondant"]
        )
        inputs["Situation_matrimoniale"] = st.selectbox(
            "Situation matrimoniale", categories["Situation_matrimoniale"]
        )
    with c2:
        inputs["Instruction_repondant"] = st.selectbox(
            "Instruction du répondant", categories["Instruction_repondant"]
        )
        inputs["Instruction_conjoint"] = st.selectbox(
            "Instruction du conjoint", categories["Instruction_conjoint"]
        )
        inputs["Taille_menage"] = st.selectbox(
            "Taille du ménage", categories["Taille_menage"]
        )
    with c3:
        inputs["Enfants_moins_5ans"] = st.selectbox(
            "Enfants de moins de 5 ans", categories["Enfants_moins_5ans"]
        )
        inputs["Personnes_60ans_plus"] = st.selectbox(
            "Personnes de 60 ans et plus", categories["Personnes_60ans_plus"]
        )

with st.expander("💰 Situation économique", expanded=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        inputs["Activite_principale"] = st.selectbox(
            "Activité principale", categories["Activite_principale"]
        )
        inputs["Revenu_regulier"] = st.selectbox(
            "Revenu régulier", categories["Revenu_regulier"]
        )
        inputs["Personnes_activite_remuneree"] = st.selectbox(
            "Personnes ayant une activité rémunérée",
            categories["Personnes_activite_remuneree"],
        )
    with c2:
        inputs["Revenu_mensuel_menage"] = st.selectbox(
            "Revenu mensuel du ménage", categories["Revenu_mensuel_menage"]
        )
        inputs["Depense_alimentation"] = st.selectbox(
            "Dépenses d'alimentation", categories["Depense_alimentation"]
        )
        inputs["Depense_transport"] = st.selectbox(
            "Dépenses de transport", categories["Depense_transport"]
        )
    with c3:
        inputs["Depense_education"] = st.selectbox(
            "Dépenses d'éducation", categories["Depense_education"]
        )

with st.expander("🌍 Conditions environnementales", expanded=True):
    c1, c2 = st.columns(2)
    with c1:
        inputs["Source_eau"] = st.selectbox(
            "Source d'eau", categories["Source_eau"]
        )
        inputs["Eau_potable_reguliere"] = st.selectbox(
            "Accès régulier à l'eau potable",
            categories["Eau_potable_reguliere"],
        )
    with c2:
        inputs["Type_toilettes"] = st.selectbox(
            "Type de toilettes", categories["Type_toilettes"]
        )
        inputs["Salubrite_environnement"] = st.selectbox(
            "Salubrité de l'environnement",
            categories["Salubrite_environnement"],
        )

lat_ok = ranges["Latitude"]["min"] <= inputs["Latitude"] <= ranges["Latitude"]["max"]
lon_ok = ranges["Longitude"]["min"] <= inputs["Longitude"] <= ranges["Longitude"]["max"]
if not (lat_ok and lon_ok):
    st.warning(
        "Les coordonnées saisies sortent du domaine géographique observé dans la base d'étude. "
        "La prédiction peut être moins fiable."
    )

st.subheader("2. Prédiction")

if st.button("🔍 Calculer la prédiction", type="primary", use_container_width=True):
    row = np.asarray([[inputs[f] for f in features]], dtype=object)

    p_access = float(model.predict_proba(row)[0, 1])
    p_non_access = 1.0 - p_access
    predicted_class = int(p_access >= threshold)
    level, icon = descriptive_level(p_access)

    c1, c2, c3 = st.columns(3)
    c1.metric("Probabilité d'accès", f"{p_access * 100:.1f} %")
    c2.metric("Probabilité de non-accès", f"{p_non_access * 100:.1f} %")
    c3.metric(
        "Classe prédite",
        "Accès" if predicted_class == 1 else "Non-accès",
    )

    st.progress(p_access)
    if predicted_class == 1:
        st.success(f"{icon} **{level}**")
    else:
        st.error(f"{icon} **{level}**")

    st.caption(
        "Les catégories de risque sont descriptives. La décision binaire du modèle reste fondée sur le seuil prédéfini de 0,50."
    )

    st.subheader("3. Principaux facteurs ayant influencé la prédiction")
    try:
        explanation = local_shap_explanation(model, row, features)
        st.dataframe(
            explanation[["Variable", "Contribution SHAP", "Sens"]],
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Une contribution SHAP positive pousse la prédiction vers une probabilité d'accès plus élevée ; "
            "une contribution négative la pousse vers une probabilité plus faible. Ces contributions sont prédictives et non causales."
        )
    except Exception as exc:
        st.warning(f"L'explication SHAP n'a pas pu être calculée : {exc}")

    report = {
        "modele": config["model_name"],
        "seuil": threshold,
        "probabilite_acces": p_access,
        "probabilite_non_acces": p_non_access,
        "classe_predite": "Accès" if predicted_class == 1 else "Non-accès",
        "niveau_descriptif": level,
        "entrees": inputs,
    }

    st.download_button(
        "⬇️ Télécharger le résultat en JSON",
        data=json.dumps(report, ensure_ascii=False, indent=2),
        file_name="prediction_acces_soins.json",
        mime="application/json",
        use_container_width=True,
    )

st.divider()
st.caption(
    "Application développée dans le cadre du mémoire sur l'analyse empirique et la prédiction de l'accès aux soins des ménages de Kinshasa."
)
