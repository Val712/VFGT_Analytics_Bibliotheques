import difflib
import pandas as pd
import streamlit as st
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ==========================================
# 1. CONFIGURATION DE LA PAGE & STYLE CSS
# ==========================================
st.set_page_config(
    page_title="Médiathèque de la Creuse",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Masquer la barre supérieure par défaut de Streamlit */
    header[data-testid="stHeader"] {
        display: none !important;
    }

    /* Bannière fixe pleine largeur : grand texte centré verticalement, aligné à gauche */
    .top-banner {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 90px;
        z-index: 999999;
        background: linear-gradient(90deg, #1e3a5f 0%, #2b5876 100%);
        padding: 0 2.5rem;
        display: flex;
        align-items: center;
        justify-content: flex-start;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.25);
        border-bottom: 1px solid rgba(255, 255, 255, 0.15);
    }
    .top-banner-title {
        margin: 0 !important;
        padding: 0 !important;
        font-size: 2rem !important;
        font-weight: 700 !important;
        color: #ffffff !important;
        line-height: 1 !important;
        letter-spacing: 0.3px;
    }

    /* Positionner le menu latéral juste sous la bannière fixe */
    section[data-testid="stSidebar"] {
        top: 90px !important;
        height: calc(100vh - 90px) !important;
        border-right: 1px solid rgba(148, 163, 184, 0.2);
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem !important;
    }

    /* Décaler le contenu principal sous la bannière fixe */
    .stMainBlockContainer, .block-container {
        padding-top: 115px !important;
    }

    /* Barre de recherche arrondie dans le menu latéral */
    section[data-testid="stSidebar"] div[data-baseweb="input"] {
        border-radius: 999px !important;
        border: 2px solid #3b82f6 !important;
        background-color: rgba(255, 255, 255, 0.07) !important;
        padding: 2px 14px !important;
        box-shadow: none !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="base-input"] {
        background-color: transparent !important;
        border: none !important;
    }
    section[data-testid="stSidebar"] input[type="text"] {
        border: none !important;
        background-color: transparent !important;
        box-shadow: none !important;
        padding: 0.45rem 0.25rem !important;
    }
    /* Masquer l'infobulle "Press Enter to apply" sous le champ texte */
    section[data-testid="stSidebar"] div[data-testid="InputInstructions"] {
        display: none !important;
    }

    /* Visuel de remplacement si cover_id est manquant */
    .cover-placeholder {
        background-color: #1e293b;
        border: 1px dashed #64748b;
        border-radius: 8px;
        height: 210px;
        display: flex;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 0.75rem;
        color: #cbd5e1;
        font-size: 0.85rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 2. CHARGEMENT DES DONNÉES & MODÈLE (EN CACHE)
# ==========================================
@st.cache_resource
def charger_donnees_et_modele():
    df = pd.read_csv("data/df_merged_nettoye.csv")

    df_reco = df.copy()
    df_reco["sujet_clean"] = df_reco["sujet"].fillna("")
    df_reco["auteur_clean"] = df_reco["auteur"].fillna("inconnu")
    df_reco["nb_pages_clean"] = df_reco["nb_pages_median"].fillna(
        df_reco["nb_pages_median"].median()
    )

    # Vectorisation & mise à l'échelle (modèle final V3)
    tfidf = TfidfVectorizer(min_df=5, max_df=0.3)
    X_sujet = tfidf.fit_transform(df_reco["sujet_clean"])

    encoder = OneHotEncoder(drop=["inconnu"], handle_unknown="ignore")
    X_auteur = encoder.fit_transform(df_reco[["auteur_clean"]])

    scaler = StandardScaler()
    X_pages = scaler.fit_transform(df_reco[["nb_pages_clean"]])

    # Assemblage avec les poids validés : Sujet (1.0), Auteur (0.2), Pages (0.1)
    X_final = hstack([1.0 * X_sujet, 0.2 * X_auteur, 0.1 * X_pages]).tocsr()

    modele = NearestNeighbors(n_neighbors=6, metric="cosine")
    modele.fit(X_final)

    return df_reco, X_final, modele


df_reco, X_final, modele_final = charger_donnees_et_modele()


# ==========================================
# 3. FONCTIONS UTILITAIRES
# ==========================================
def trouver_colonne(df, candidats):
    """Retrouve le nom exact d'une colonne parmi plusieurs variantes possibles."""
    for col in candidats:
        if col in df.columns:
            return col
    return None


def afficher_couverture(cover_id, titre, taille="M", largeur=None):
    """Affiche la couverture Open Library ou un visuel propre si absente."""
    if pd.notna(cover_id):
        try:
            cid = int(float(cover_id))
            if cid > 0:
                url = f"https://covers.openlibrary.org/b/id/{cid}-{taille}.jpg"
                if largeur:
                    st.image(url, width=largeur)
                else:
                    st.image(url, use_container_width=True)
                return
        except (ValueError, TypeError):
            pass

    st.markdown(
        f'<div class="cover-placeholder">📘<br>{titre[:45]}</div>',
        unsafe_allow_html=True,
    )


def rechercher_et_recommander(titre_livre):
    """Retourne l'index du livre trouvé et la liste des 5 index recommandés."""
    saisie = titre_livre.strip().lower()
    if not saisie:
        return None, []

    titres_lower = df_reco["titre"].fillna("").str.lower()

    # 1. Recherche du titre le plus ressemblant (tolère les fautes de frappe)
    proches = difflib.get_close_matches(saisie, titres_lower.tolist(), n=1, cutoff=0.75)

    if proches:
        resultat = df_reco[titres_lower == proches[0]]
    else:
        # 2. Recherche partielle si titre incomplet (ex: "Harry Potter")
        resultat = df_reco[
            df_reco["titre"].str.contains(saisie, case=False, na=False, regex=False)
        ]

    if resultat.empty:
        return None, []

    # Si plusieurs éditions correspondent, on privilégie le plus lu
    col_tri = "nb_lecteurs" if "nb_lecteurs" in resultat.columns else "titre"
    idx = resultat.sort_values(col_tri, ascending=False).index[0]

    _, indices = modele_final.kneighbors(X_final[idx])
    voisins = [v for v in indices[0] if v != idx][:5]
    return idx, voisins


def ouvrir_fiche_livre(idx):
    """Ouvre la page détaillée du livre cliqué."""
    st.session_state.selected_book_idx = idx
    st.session_state.page = "FicheLivre"


# ==========================================
# 4. ÉTAT DE NAVIGATION (PAGE INITIALE = ACCUEIL)
# ==========================================
if "page" not in st.session_state:
    st.session_state.page = "Accueil"
if "query" not in st.session_state:
    st.session_state.query = ""
if "sidebar_search" not in st.session_state:
    st.session_state.sidebar_search = ""
if "selected_book_idx" not in st.session_state:
    st.session_state.selected_book_idx = None


def lancer_recherche_depuis_sidebar():
    """Déclenché automatiquement lorsqu'on appuie sur Entrée dans la barre latérale."""
    st.session_state.query = st.session_state.sidebar_search
    st.session_state.page = "Recherche"
    st.session_state.selected_book_idx = None


# ==========================================
# 5. BANNIÈRE FIXE EN HAUT DE L'ÉCRAN
# ==========================================
st.markdown(
    """
    <div class="top-banner">
        <span class="top-banner-title">📚 Médiathèque de la Creuse</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 6. MENU LATÉRAL FIXE (BARRE DE RECHERCHE + 3 PAGES)
# ==========================================
with st.sidebar:
    # Appuyer sur Entrée lance directement la recherche et bascule sur la page dédiée
    st.text_input(
        "Rechercher un livre",
        key="sidebar_search",
        placeholder="🔍 Rechercher un titre (Entrée)...",
        label_visibility="collapsed",
        on_change=lancer_recherche_depuis_sidebar,
    )

    st.markdown("---")

    if st.button("ACCUEIL", use_container_width=True):
        st.session_state.page = "Accueil"
        st.session_state.selected_book_idx = None
        st.rerun()

    if st.button("Profil", use_container_width=True):
        st.session_state.page = "Profil"
        st.session_state.selected_book_idx = None
        st.rerun()

    if st.button("À propos", use_container_width=True):
        st.session_state.page = "À propos"
        st.session_state.selected_book_idx = None
        st.rerun()


# ==========================================
# 7. AFFICHAGE DES PAGES
# ==========================================

# --- PAGE 1 : ACCUEIL (PAGE INITIALE, VIDE POUR L'ÉQUIPE) ---
if st.session_state.page == "Accueil":
    st.header("Accueil")
    st.info(
        "Espace réservé : carrousels horizontaux par catégories (Fiction, BD Manga, Littérature) et filtres SQL."
    )


# --- PAGE 2 : RECHERCHE & 5 RECOMMANDATIONS (TA PARTIE) ---
elif st.session_state.page == "Recherche":
    st.header("Recherche & Recommandations")

    if not st.session_state.query.strip():
        st.info(
            "Entrez le titre d'un livre dans la barre de recherche à gauche puis appuyez sur Entrée."
        )
    else:
        idx_choisi, indices_recos = rechercher_et_recommander(st.session_state.query)

        if idx_choisi is None:
            st.warning(
                f"Aucun livre trouvé pour « {st.session_state.query} » dans le catalogue."
            )
        else:
            livre = df_reco.loc[idx_choisi]

            # --- BLOC DU HAUT : LIVRE CHOISI ---
            st.subheader("Livre sélectionné")
            with st.container(border=True):
                col_img, col_infos = st.columns([1, 4])
                with col_img:
                    afficher_couverture(
                        livre.get("cover_id"), livre["titre"], taille="M", largeur=150
                    )
                with col_infos:
                    st.markdown(f"### {livre['titre']}")
                    st.write(f"**Auteur :** {livre['auteur_clean']}")
                    st.write(
                        f"**Nombre de pages :** {int(livre['nb_pages_clean'])} pages"
                    )

                    sujets_txt = str(livre.get("sujet", "")).strip()
                    if sujets_txt and sujets_txt.lower() != "nan":
                        apercu_sujets = ", ".join(sujets_txt.split(", ")[:8])
                        st.write(f"**Thèmes :** {apercu_sujets}")

                    if st.button(
                        "📖 Ouvrir la fiche complète du livre",
                        key=f"btn_main_{idx_choisi}",
                    ):
                        ouvrir_fiche_livre(idx_choisi)
                        st.rerun()

            st.markdown("---")

            # --- BLOC DU BAS : 5 LIVRES RECOMMANDÉS ---
            st.subheader("5 livres recommandés pour vous")
            cols = st.columns(5)

            for col, idx_reco in zip(cols, indices_recos):
                reco = df_reco.loc[idx_reco]
                with col:
                    with st.container(border=True):
                        afficher_couverture(
                            reco.get("cover_id"), reco["titre"], taille="M"
                        )
                        st.markdown(f"**{reco['titre']}**")
                        st.caption(f"✍️ {reco['auteur_clean']}")
                        st.caption(f"📄 {int(reco['nb_pages_clean'])} pages")
                        if st.button(
                            "Voir le livre",
                            key=f"btn_reco_{idx_reco}",
                            use_container_width=True,
                        ):
                            ouvrir_fiche_livre(idx_reco)
                            st.rerun()


# --- PAGE DÉTAIL D'UN LIVRE (AU CLIC SUR LE LIVRE CHOISI OU RECOMMANDÉ) ---
elif st.session_state.page == "FicheLivre":
    idx = st.session_state.selected_book_idx
    if idx is None or idx not in df_reco.index:
        st.session_state.page = "Recherche"
        st.rerun()

    livre = df_reco.loc[idx]

    col_retour, col_reco_from = st.columns([1, 2])
    with col_retour:
        if st.button("⬅ Retour aux résultats", use_container_width=True):
            st.session_state.page = "Recherche"
            st.session_state.selected_book_idx = None
            st.rerun()
    with col_reco_from:
        if st.button(
            "🔍 Lancer une recommandation à partir de ce livre",
            use_container_width=True,
        ):
            st.session_state.query = livre["titre"]
            st.session_state.sidebar_search = livre["titre"]
            st.session_state.page = "Recherche"
            st.session_state.selected_book_idx = None
            st.rerun()

    st.markdown("---")

    col_resume = trouver_colonne(
        df_reco, ["resume", "description", "synopsis", "summary"]
    )
    col_date = trouver_colonne(
        df_reco,
        [
            "date_publication",
            "annee_publication",
            "first_publish_year",
            "publish_date",
            "date",
            "annee",
        ],
    )
    col_note = trouver_colonne(
        df_reco,
        ["note", "note_moyenne", "rating", "ratings_average", "average_rating"],
    )

    col_gauche, col_droite = st.columns([1, 3])

    with col_gauche:
        afficher_couverture(livre.get("cover_id"), livre["titre"], taille="L")

    with col_droite:
        st.title(livre["titre"])
        st.markdown(f"#### ✍️ Auteur : {livre['auteur_clean']}")

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            val_date = (
                livre[col_date]
                if col_date and pd.notna(livre[col_date])
                else "Non renseignée"
            )
            st.metric("Date de parution", str(val_date))
        with m2:
            if col_note and pd.notna(livre[col_note]):
                st.metric("Note", f"{livre[col_note]} / 5")
            else:
                st.metric("Note", "Non noté")
        with m3:
            st.metric("Pages", f"{int(livre['nb_pages_clean'])}")
        with m4:
            if "nb_lecteurs" in df_reco.columns and pd.notna(livre["nb_lecteurs"]):
                st.metric("Lecteurs", f"{int(livre['nb_lecteurs'])}")
            else:
                st.metric("Référence", str(livre.get("work_id", "-")))

        st.markdown("---")

        st.subheader("Résumé")
        if col_resume and pd.notna(livre[col_resume]) and str(livre[col_resume]).strip():
            st.write(str(livre[col_resume]))
        else:
            st.info("Aucun résumé disponible pour ce livre dans le catalogue.")

        st.subheader("Thèmes & catégories")
        sujets_txt = str(livre.get("sujet", "")).strip()
        if sujets_txt and sujets_txt.lower() != "nan":
            st.write(sujets_txt)
        else:
            st.caption("Aucun thème renseigné.")


# --- PAGE 3 : PROFIL (VIDE POUR L'ÉQUIPE) ---
elif st.session_state.page == "Profil":
    st.header("Profil lecteur")
    st.info(
        "Espace réservé : connexion (login / signin), déconnexion et informations du profil."
    )


# --- PAGE 4 : À PROPOS (VIDE POUR L'ÉQUIPE) ---
elif st.session_state.page == "À propos":
    st.header("À propos de la Médiathèque de la Creuse")
    st.info("Espace réservé : présentation statique de la Médiathèque de la Creuse.")