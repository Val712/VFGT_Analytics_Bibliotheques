import difflib
import pandas as pd
import streamlit as st
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _get_cover_url(cover_id, size: str = "M") -> str:
    """Retourne l'URL de couverture Open Library ou l'image par défaut du projet."""
    if pd.notna(cover_id) and str(cover_id).strip() != "":
        try:
            cid = int(float(cover_id))
            if cid > 0:
                return f"https://covers.openlibrary.org/b/id/{cid}-{size}.jpg"
        except (ValueError, TypeError):
            pass
    return "https://via.placeholder.com/240x360.png?text=Couverture+indisponible"


@st.cache_resource
def _preparer_modele(_df: pd.DataFrame):
    """Prépare les features et entraîne NearestNeighbors une seule fois en mémoire."""
    df_clean = _df.reset_index(drop=True).copy()

    df_clean["titre_clean"] = df_clean["titre"].fillna("Titre sans nom").astype(str)
    df_clean["auteur_clean"] = df_clean["auteur"].fillna("Auteur inconnu").astype(str)
    df_clean["sujet_clean"] = df_clean["sujet"].fillna("").astype(str)

    mediane_pages = df_clean["nb_pages_median"].median()
    df_clean["nb_pages_clean"] = df_clean["nb_pages_median"].fillna(
        mediane_pages if pd.notna(mediane_pages) else 200
    )

    # 1. TF-IDF sur les sujets (paramètres validés V3)
    tfidf = TfidfVectorizer(min_df=5, max_df=0.3)
    X_sujet = tfidf.fit_transform(df_clean["sujet_clean"])

    # 2. Encodage de l'auteur en ignorant "Auteur inconnu"
    drop_cats = ["Auteur inconnu"] if "Auteur inconnu" in df_clean["auteur_clean"].values else None
    encoder = OneHotEncoder(drop=drop_cats, handle_unknown="ignore")
    X_auteur = encoder.fit_transform(df_clean[["auteur_clean"]])

    # 3. Normalisation du nombre de pages
    scaler = StandardScaler()
    X_pages = scaler.fit_transform(df_clean[["nb_pages_clean"]])

    # Assemblage pondéré : Sujet (1.0), Auteur (0.2), Pages (0.1)
    X_final = hstack([1.0 * X_sujet, 0.2 * X_auteur, 0.1 * X_pages]).tocsr()

    n_voisins = min(6, len(df_clean))
    modele = NearestNeighbors(n_neighbors=n_voisins, metric="cosine")
    modele.fit(X_final)

    return df_clean, X_final, modele


def _trouver_livre_et_voisins(
    df_clean: pd.DataFrame,
    X_final,
    modele: NearestNeighbors,
    query: str = "",
    work_id_cible: str | None = None,
) -> tuple[int | None, list[int]]:
    """Trouve le livre cible (par work_id ou par recherche texte) et ses 5 plus proches voisins."""
    idx = None

    # Cas 1 : l'utilisateur a cliqué sur "Trouver des livres similaires" dans une fiche
    if work_id_cible and "work_id" in df_clean.columns:
        match_id = df_clean[df_clean["work_id"] == work_id_cible]
        if not match_id.empty:
            idx = int(match_id.index[0])

    # Cas 2 : recherche saisie dans la barre latérale (titre ou auteur)
    if idx is None:
        saisie = query.strip().lower()
        if not saisie:
            return None, []

        titres_lower = df_clean["titre_clean"].str.lower()
        proches = difflib.get_close_matches(saisie, titres_lower.tolist(), n=1, cutoff=0.75)

        if proches:
            resultat = df_clean[titres_lower == proches[0]]
        else:
            resultat = df_clean[
                df_clean["titre_clean"].str.contains(saisie, case=False, na=False, regex=False)
            ]

        if resultat.empty:
            resultat = df_clean[
                df_clean["auteur_clean"].str.contains(saisie, case=False, na=False, regex=False)
            ]

        if resultat.empty:
            return None, []

        if "nb_notes" in resultat.columns:
            idx = int(resultat.sort_values("nb_notes", ascending=False).index[0])
        else:
            idx = int(resultat.index[0])

    _, indices = modele.kneighbors(X_final[idx])
    voisins = [int(v) for v in indices[0] if int(v) != idx][:5]
    return idx, voisins


def afficher_recommandations(
    df: pd.DataFrame,
    query: str = "",
    work_id_cible: str | None = None,
) -> None:
    """Affiche le livre sélectionné et ses 5 recommandations KNN dans l'interface."""
    df_clean, X_final, modele = _preparer_modele(df)

    idx_choisi, indices_recos = _trouver_livre_et_voisins(
        df_clean, X_final, modele, query=query, work_id_cible=work_id_cible
    )

    if idx_choisi is None:
        st.warning(f"Aucun livre trouvé pour « {query.strip()} » dans le catalogue.")
        return

    livre = df_clean.loc[idx_choisi]

    # --- EN-TÊTE & LIVRE SÉLECTIONNÉ ---
    col_h1, col_h2 = st.columns([5, 1])
    with col_h1:
        st.subheader("🎯 Livre sélectionné")
    with col_h2:
        if work_id_cible and st.button("✖ Fermer", key="close_knn_reco", use_container_width=True):
            st.session_state.pop("livre_selectionne", None)
            st.session_state.pop("work_id_selectionne", None)
            st.rerun()

    with st.container(border=True):
        col_img, col_infos = st.columns([1, 4], gap="large")
        with col_img:
            st.image(_get_cover_url(livre.get("cover_id"), size="M"), width=150)
        with col_infos:
            st.markdown(f"### {livre['titre_clean']}")
            st.markdown(f"**Auteur :** {livre['auteur_clean']}")
            st.markdown(f"**Pagination médiane :** {int(livre['nb_pages_clean'])} pages")

            sujets_raw = livre["sujet_clean"].strip()
            if sujets_raw:
                tags = [t.strip() for t in sujets_raw.split(",") if t.strip()][:8]
                badges_html = "".join(f"<span class='tag-badge'>{t}</span>" for t in tags)
                st.markdown(badges_html, unsafe_allow_html=True)

            st.markdown("")
            if st.button("📖 Voir la fiche", key=f"knn_main_{livre['work_id']}"):
                st.session_state["fiche_work_id"] = livre["work_id"]
                st.rerun()

    # --- 5 LIVRES RECOMMANDÉS ---
    st.subheader("✨ 5 livres recommandés pour vous")
    cols = st.columns(5)

    for i, (col, idx_reco) in enumerate(zip(cols, indices_recos)):
        reco = df_clean.loc[idx_reco]
        with col:
            st.image(_get_cover_url(reco.get("cover_id"), size="M"), use_container_width=True)
            st.markdown(f"**{reco['titre_clean']}**")
            st.markdown(f"<div class='book-author'>{reco['auteur_clean']}</div>", unsafe_allow_html=True)
            if st.button(
                "📖 Voir la fiche",
                key=f"knn_reco_{i}_{reco['work_id']}",
                use_container_width=True,
            ):
                st.session_state["fiche_work_id"] = reco["work_id"]
                st.rerun()

    st.divider()