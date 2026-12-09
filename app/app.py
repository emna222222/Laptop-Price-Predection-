from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "resultats_modele_cv_pipeline" / "meilleur_modele.joblib"
TRAIN_FEATURES_PATH = (
    PROJECT_ROOT / "data_prep_modele_cv_pipeline" / "X_train_raw.csv"
)

EXPECTED_FEATURES = [
    "Score CPU",
    "Cœurs",
    "Threads",
    "TDP (W)",
    "Cache (MB)",
    "Score GPU",
    "VRAM (GB)",
    "Mois",
    "CPU",
    "GPU",
    "Etat_Reconditionne",
]
CPU_FEATURES = ["Score CPU", "Cœurs", "Threads", "TDP (W)", "Cache (MB)"]
GPU_FEATURES = ["Score GPU", "VRAM (GB)"]
INTEGER_FEATURES = {
    "Score CPU",
    "Cœurs",
    "Threads",
    "TDP (W)",
    "Cache (MB)",
    "Score GPU",
    "VRAM (GB)",
}
FEATURE_LABELS = {
    "Score CPU": "Score CPU (points)",
    "Cœurs": "Cœurs",
    "Threads": "Threads",
    "TDP (W)": "TDP (W)",
    "Cache (MB)": "Cache (MB)",
    "Score GPU": "Score GPU (points)",
    "VRAM (GB)": "VRAM (GB)",
}
STATE_LABELS = {0: "Neuf", 1: "Reconditionné"}


@st.cache_resource(show_spinner="Chargement du modèle sauvegardé...")
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    model_features = getattr(model, "feature_names_in_", None)
    if model_features is None:
        raise ValueError("Le pipeline sauvegardé ne fournit pas son schéma d'entrée.")
    if list(model_features) != EXPECTED_FEATURES:
        raise ValueError(
            "Le schéma du pipeline ne correspond pas aux caractéristiques "
            f"attendues : {list(model_features)}"
        )
    return model


@st.cache_data(show_spinner=False)
def load_training_features():
    if not TRAIN_FEATURES_PATH.is_file():
        raise FileNotFoundError(
            f"Partition d'entraînement introuvable : {TRAIN_FEATURES_PATH}"
        )

    features = pd.read_csv(TRAIN_FEATURES_PATH, encoding="utf-8")
    if list(features.columns) != EXPECTED_FEATURES:
        raise ValueError(
            "Les colonnes de la partition d'entraînement ne correspondent pas "
            f"au modèle : {list(features.columns)}"
        )
    if features[EXPECTED_FEATURES].isnull().any().any():
        raise ValueError("La partition contient des caractéristiques manquantes.")
    return features


def build_input_frame(values):
    missing = [column for column in EXPECTED_FEATURES if column not in values]
    extra = [column for column in values if column not in EXPECTED_FEATURES]
    if missing or extra:
        raise ValueError(
            f"Caractéristiques invalides. Manquantes : {missing}; inattendues : {extra}"
        )
    return pd.DataFrame(
        [[values[column] for column in EXPECTED_FEATURES]],
        columns=EXPECTED_FEATURES,
    )


def predict_price(model, input_frame):
    if list(input_frame.columns) != EXPECTED_FEATURES:
        raise ValueError("L'ordre des colonnes ne correspond pas au pipeline.")

    predictions = np.asarray(model.predict(input_frame)).reshape(-1)
    if predictions.size != 1:
        raise ValueError("Le modèle n'a pas renvoyé exactement une prédiction.")

    price = float(predictions[0])
    if not np.isfinite(price) or price < 0:
        raise ValueError(f"Le modèle a renvoyé un prix invalide : {price}")
    return price


def number_input_from_observations(container, label, column, observations, key):
    values = pd.to_numeric(observations[column], errors="raise").dropna()
    if values.empty:
        raise ValueError(f"Aucune valeur d'entraînement disponible pour {column}.")

    minimum = float(values.min())
    maximum = float(values.max())
    default = float(values.median())
    is_integer = column in INTEGER_FEATURES and np.allclose(
        values.to_numpy(dtype=float), np.round(values.to_numpy(dtype=float))
    )
    help_text = (
        "Valeurs bornées à la plage observée dans les données d'entraînement "
        "pour cette combinaison CPU/GPU."
    )
    if np.isclose(minimum, maximum):
        help_text += " Cette caractéristique est fixe pour cette combinaison observée."

    if is_integer:
        min_value = int(round(minimum))
        max_value = int(round(maximum))
        value = int(round(default))
        return container.number_input(
            label,
            min_value=min_value,
            max_value=max_value,
            value=value,
            step=1,
            key=key,
            help=help_text,
            disabled=min_value == max_value,
        )

    unique_values = np.sort(values.unique().astype(float))
    differences = np.diff(unique_values)
    positive_differences = differences[differences > 0]
    step = (
        float(positive_differences.min())
        if positive_differences.size
        else max((maximum - minimum) / 100, 0.01)
    )
    return container.number_input(
        label,
        min_value=minimum,
        max_value=maximum,
        value=default,
        step=step,
        format="%.2f",
        key=key,
        help=help_text,
        disabled=np.isclose(minimum, maximum),
    )


def format_euros(value):
    return f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", " ")


def main():
    st.set_page_config(page_title="Laptop Price Predictor", layout="wide")
    st.title("Laptop Price Predictor")
    st.caption(
        "Estimez le prix hors taxes d'un ordinateur à partir de ses caractéristiques "
        "techniques et du modèle sauvegardé."
    )

    try:
        model = load_model()
        training_features = load_training_features()
    except (FileNotFoundError, ImportError, OSError, ValueError) as error:
        st.error(f"Impossible de charger le modèle ou les données de référence : {error}")
        st.stop()

    supported_pairs = training_features[["CPU", "GPU"]].drop_duplicates()
    cpu_options = sorted(supported_pairs["CPU"].astype(str).unique())

    with st.container(border=True):
        st.subheader("Configuration matérielle")
        cpu_column, gpu_column = st.columns(2)
        cpu = cpu_column.selectbox("CPU", cpu_options, key="cpu_choice")

        gpu_options = sorted(
            supported_pairs.loc[supported_pairs["CPU"] == cpu, "GPU"]
            .astype(str)
            .unique()
        )
        if not gpu_options:
            st.error("Aucun GPU observé pour le CPU sélectionné.")
            st.stop()
        if (
            "gpu_choice" in st.session_state
            and st.session_state["gpu_choice"] not in gpu_options
        ):
            del st.session_state["gpu_choice"]
        gpu = gpu_column.selectbox("GPU compatible observé", gpu_options, key="gpu_choice")

    selected_rows = training_features.loc[
        (training_features["CPU"] == cpu) & (training_features["GPU"] == gpu)
    ]
    if selected_rows.empty:
        st.error("Cette combinaison CPU/GPU n'existe pas dans les données d'entraînement.")
        st.stop()

    with st.form("laptop_features"):
        st.subheader("Caractéristiques du processeur")
        cpu_columns = st.columns(3)
        numeric_values = {}
        for index, feature in enumerate(CPU_FEATURES):
            numeric_values[feature] = number_input_from_observations(
                cpu_columns[index % len(cpu_columns)],
                FEATURE_LABELS[feature],
                feature,
                selected_rows,
                key=f"cpu_{feature}_{cpu}_{gpu}",
            )

        st.subheader("Caractéristiques graphiques")
        gpu_columns = st.columns(2)
        for index, feature in enumerate(GPU_FEATURES):
            numeric_values[feature] = number_input_from_observations(
                gpu_columns[index],
                FEATURE_LABELS[feature],
                feature,
                selected_rows,
                key=f"gpu_{feature}_{cpu}_{gpu}",
            )

        st.subheader("Autres caractéristiques")
        other_columns = st.columns(2)
        months = sorted(
            pd.to_numeric(selected_rows["Mois"], errors="raise").astype(int).unique()
        )
        month_default = int(selected_rows["Mois"].mode().iloc[0])
        month = other_columns[0].selectbox(
            "Mois (1 à 12)",
            months,
            index=months.index(month_default),
            key=f"month_{cpu}_{gpu}",
            help="Choisissez un mois effectivement observé pour cette combinaison.",
        )

        state_values = sorted(
            pd.to_numeric(training_features["Etat_Reconditionne"], errors="raise")
            .astype(int)
            .unique()
        )
        if not set(state_values).issubset(STATE_LABELS):
            raise ValueError("Valeur d'état inconnue dans les données d'entraînement.")
        state_label = other_columns[1].selectbox(
            "État",
            [STATE_LABELS[value] for value in state_values],
            key="laptop_state",
        )
        state = next(value for value in state_values if STATE_LABELS[value] == state_label)

        submitted = st.form_submit_button(
            "Estimer le prix",
            type="primary",
            icon=":material/price_check:",
        )

    if submitted:
        values = {
            **numeric_values,
            "Mois": month,
            "CPU": cpu,
            "GPU": gpu,
            "Etat_Reconditionne": state,
        }
        try:
            input_frame = build_input_frame(values)
            price = predict_price(model, input_frame)
        except (TypeError, ValueError, RuntimeError) as error:
            st.error(f"La prédiction n'a pas pu être calculée : {error}")
            return

        st.success("Estimation calculée à partir des caractéristiques sélectionnées.")
        st.metric("Prix estimé HT", f"{format_euros(price)} €")

        summary_values = []
        for feature in EXPECTED_FEATURES:
            value = values[feature]
            if feature == "Etat_Reconditionne":
                value = STATE_LABELS[value]
            summary_values.append({"Caractéristique": feature, "Valeur": str(value)})
        st.subheader("Récapitulatif des caractéristiques")
        st.table(pd.DataFrame(summary_values))
        st.caption(
            "Cette estimation est indicative. Le modèle a été entraîné sur les données "
            "du projet et ne remplace pas un prix de vente vérifié."
        )


if __name__ == "__main__":
    main()
