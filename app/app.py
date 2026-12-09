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
DATASET_PATH = PROJECT_ROOT / "data" / "dataset_2026.csv"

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
DATASET_COLUMNS = [
    "ID_Modèle",
    "Modèle",
    "Date de sortie ou de collecte du prix",
    "CPU",
    "Score CPU",
    "Cœurs",
    "Threads",
    "TDP (W)",
    "Cache (MB)",
    "GPU",
    "Score GPU",
    "VRAM (GB)",
    "Canal de vente",
    "Vendeur",
    "Pays",
    "TVA (%)",
    "État",
    "Garantie (mois)",
    "Prix (€)",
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
STATE_VALUES = {label: value for value, label in STATE_LABELS.items()}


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


@st.cache_data(show_spinner=False)
def load_dataset():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Dataset introuvable : {DATASET_PATH}")

    dataset = pd.read_csv(DATASET_PATH, encoding="utf-8")
    if list(dataset.columns) != DATASET_COLUMNS:
        raise ValueError(
            "Les colonnes du dataset ne correspondent pas au schéma attendu : "
            f"{list(dataset.columns)}"
        )
    if dataset[DATASET_COLUMNS].isnull().any().any():
        raise ValueError("Le dataset contient des caractéristiques manquantes.")
    return dataset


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


def select_from_observations(container, label, column, observations, key, help_text=None):
    values = observations[column].dropna()
    if values.empty:
        raise ValueError(f"Aucune valeur disponible pour {column}.")

    options = sorted(values.unique().tolist())
    default = values.mode().iloc[0]
    return container.selectbox(
        label,
        options,
        index=options.index(default),
        key=key,
        help=help_text,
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
        dataset = load_dataset()
    except (FileNotFoundError, ImportError, OSError, ValueError) as error:
        st.error(f"Impossible de charger le modèle ou les données de référence : {error}")
        st.stop()

    supported_pairs = training_features[["CPU", "GPU"]].drop_duplicates()
    cpu_options = sorted(supported_pairs["CPU"].astype(str).unique())
    dataset_brands = dataset["Modèle"].astype(str).str.split().str[0]

    with st.container(border=True):
        st.subheader("Identification et configuration matérielle")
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

        matching_dataset_rows = dataset.loc[
            (dataset["CPU"] == cpu) & (dataset["GPU"] == gpu)
        ]
        if matching_dataset_rows.empty:
            st.error("Aucun laptop de cette configuration n'existe dans le dataset.")
            st.stop()

        matching_brands = dataset_brands.loc[matching_dataset_rows.index]
        brand_options = sorted(matching_brands.unique().tolist())
        brand = st.selectbox(
            "Marque",
            brand_options,
            key=f"brand_{cpu}_{gpu}",
            help="Marque déduite du premier mot du modèle, car le dataset n'a pas de colonne dédiée.",
        )
        matching_brand_rows = matching_dataset_rows.loc[
            matching_brands == brand
        ]
        model_options = sorted(matching_brand_rows["Modèle"].astype(str).unique())
        laptop_model = st.selectbox(
            "Modèle du laptop",
            model_options,
            key=f"laptop_model_{cpu}_{gpu}_{brand}",
        )

    selected_rows = training_features.loc[
        (training_features["CPU"] == cpu) & (training_features["GPU"] == gpu)
    ]
    if selected_rows.empty:
        st.error("Cette combinaison CPU/GPU n'existe pas dans les données d'entraînement.")
        st.stop()

    product_rows = matching_brand_rows.loc[
        matching_brand_rows["Modèle"] == laptop_model
    ]
    if product_rows.empty:
        st.error("Aucune fiche correspondante n'existe dans le dataset.")
        st.stop()

    with st.form("laptop_features"):
        st.subheader("Spécifications du processeur")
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

        st.subheader("Spécifications graphiques")
        gpu_columns = st.columns(2)
        for index, feature in enumerate(GPU_FEATURES):
            numeric_values[feature] = number_input_from_observations(
                gpu_columns[index],
                FEATURE_LABELS[feature],
                feature,
                selected_rows,
                key=f"gpu_{feature}_{cpu}_{gpu}",
            )

        st.subheader("Informations commerciales")
        sales_columns = st.columns(3)
        country = select_from_observations(
            sales_columns[0], "Pays", "Pays", product_rows, "sales_country"
        )
        seller = select_from_observations(
            sales_columns[1], "Vendeur", "Vendeur", product_rows, "sales_seller"
        )
        channel = select_from_observations(
            sales_columns[2],
            "Canal de vente",
            "Canal de vente",
            product_rows,
            "sales_channel",
        )
        detail_columns = st.columns(3)
        observed_dates = product_rows[
            "Date de sortie ou de collecte du prix"
        ].astype(str)
        observed_months = set(
            pd.to_numeric(selected_rows["Mois"], errors="raise").astype(int)
        )
        observed_dates = observed_dates.loc[
            pd.to_datetime(observed_dates, errors="raise").dt.month.isin(
                observed_months
            )
        ]
        if observed_dates.empty:
            raise ValueError(
                "Aucune date du dataset ne correspond aux mois observés "
                "pour cette configuration dans les données d'entraînement."
            )
        date_options = sorted(observed_dates.unique().tolist())
        date_default = observed_dates.mode().iloc[0]
        selected_date = detail_columns[0].selectbox(
            "Date de sortie ou de collecte du prix",
            date_options,
            index=date_options.index(date_default),
            key="collection_date",
            help="Date issue des observations du modèle dans le dataset.",
        )
        month = int(pd.to_datetime(selected_date, errors="raise").month)

        warranty = select_from_observations(
            detail_columns[1],
            "Garantie (mois)",
            "Garantie (mois)",
            product_rows,
            "sales_warranty",
        )
        vat = select_from_observations(
            detail_columns[2], "TVA (%)", "TVA (%)", product_rows, "sales_vat"
        )

        training_state_values = sorted(
            pd.to_numeric(training_features["Etat_Reconditionne"], errors="raise")
            .astype(int)
            .unique()
        )
        if not set(training_state_values).issubset(STATE_LABELS):
            raise ValueError("Valeur d'état inconnue dans les données d'entraînement.")
        dataset_state_labels = sorted(product_rows["État"].astype(str).unique())
        if not set(dataset_state_labels).issubset(STATE_VALUES):
            raise ValueError("Valeur d'état inconnue dans le dataset.")
        state_options = [
            label
            for label in dataset_state_labels
            if STATE_VALUES[label] in training_state_values
        ]
        if not state_options:
            raise ValueError("Aucun état compatible avec le modèle n'existe.")
        state_label = st.selectbox(
            "État",
            state_options,
            index=state_options.index(
                product_rows["État"].mode().iloc[0]
                if product_rows["État"].mode().iloc[0] in state_options
                else state_options[0]
            ),
            key="laptop_state",
        )
        state = STATE_VALUES[state_label]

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

        model_summary_values = []
        for feature in EXPECTED_FEATURES:
            value = values[feature]
            if feature == "Etat_Reconditionne":
                value = STATE_LABELS[value]
            model_summary_values.append(
                {"Variable envoyée au modèle": feature, "Valeur": str(value)}
            )
        st.subheader("Récapitulatif")
        st.caption("Les 11 variables ci-dessous sont les seules transmises au modèle.")
        st.table(
            pd.DataFrame(model_summary_values),
            alt="Les onze caractéristiques transmises au modèle de prédiction.",
        )

        model_id = product_rows["ID_Modèle"].astype(str).iloc[0]
        additional_summary = [
            {"Information complémentaire": "Identifiant du dataset", "Valeur": model_id},
            {"Information complémentaire": "Marque", "Valeur": brand},
            {"Information complémentaire": "Modèle du laptop", "Valeur": laptop_model},
            {"Information complémentaire": "Pays", "Valeur": country},
            {"Information complémentaire": "Vendeur", "Valeur": seller},
            {"Information complémentaire": "Canal de vente", "Valeur": channel},
            {
                "Information complémentaire": "Date de collecte du prix",
                "Valeur": selected_date,
            },
            {"Information complémentaire": "Garantie (mois)", "Valeur": str(warranty)},
            {"Information complémentaire": "TVA (%)", "Valeur": str(vat)},
            {"Information complémentaire": "État", "Valeur": state_label},
        ]
        st.table(
            pd.DataFrame(additional_summary),
            alt="Informations du laptop et contexte commercial, non transmis au modèle.",
        )
        st.caption(
            "La TVA, la garantie, le vendeur, le canal, le pays et le modèle sont affichés "
            "à titre informatif et ne sont pas transmis au modèle. Le prix du dataset est "
            "la cible d'entraînement; seule l'estimation HT est affichée ici. "
            "Cette estimation est indicative."
        )


if __name__ == "__main__":
    main()
