import base64
from math import ceil
from pathlib import Path
import pandas as pd
import streamlit as st

try:
    from recommandation import afficher_recommandations
except ImportError:
    from src.recommandation import afficher_recommandations

try:
    from profil import afficher_profil
except ImportError:
    from src.profil import afficher_profil


# 1. Configuration de la page
st.set_page_config(
    page_title="Médiathèques de la Creuse — Recommandation",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Charte visuelle (VFGT Analytics / Médiathèques)
st.markdown(
    """
    <style>
    .top-banner {
        background-color: #0B2239;
        color: white;
        padding: 1.2rem 1.8rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        border-left: 6px solid #0077C8;
    }
    .banner-header {
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .banner-logo {
        height: 52px;
        width: 52px;
        object-fit: contain;
        background-color: white;
        padding: 4px;
        border-radius: 8px;
        flex-shrink: 0;
    }
    .top-banner h1 {
        margin: 0;
        font-size: 1.6rem;
        color: white;
    }
    .top-banner p {
        margin: 0.3rem 0 0 0;
        color: #CBD5E1;
        font-size: 0.95rem;
    }
    .book-author {
        font-size: 0.82rem;
        color: #64748B;
        margin-top: 0.15rem;
        margin-bottom: 0.5rem;
    }
    .page-indicator {
        font-size: 0.85rem;
        color: #475569;
        font-weight: 600;
        text-align: center;
        padding-top: 0.35rem;
    }
    .tag-badge {
        display: inline-block;
        background-color: #E0F2FE;
        color: #0369A1;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 0.15rem 0.25rem 0.15rem 0;
    }
    /* Rend le bouton-titre discret et lisible comme un titre de carte */
    div[data-testid="stButton"] button[kind="tertiary"] {
        text-align: left;
        justify-content: flex-start;
        padding: 0.25rem 0 0 0;
        font-weight: 700;
        color: #0B2239;
        height: auto;
        min-height: 2.4em;
        white-space: normal;
        line-height: 1.25;
    }
    div[data-testid="stButton"] button[kind="tertiary"]:hover {
        color: #0077C8;
    }
  
    section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="tertiary"] p {
        font-size: 1.25rem !important;
        font-weight: 700 !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="tertiary"] {
        min-height: auto !important;
        padding: 0.15rem 0 !important;
        justify-content: flex-start !important;
        text-align: left !important;
        width: 100% !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="tertiary"] > div,
    section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="tertiary"] p {
        font-size: 1.25rem !important;
        font-weight: 700 !important;
        text-align: left !important;
        justify-content: flex-start !important;
        width: 100% !important;
        margin: 0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# 3. Chargement des données et du logo
BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR.parent if BASE_DIR.name == "src" else BASE_DIR
CANDIDATE_PATHS = [
    REPO_DIR / "data" / "df_merged_nettoye.csv",
    REPO_DIR / "Data" / "cleaned" / "df_merged_nettoye.csv",
]
CSV_PATH = next((p for p in CANDIDATE_PATHS if p.exists()), CANDIDATE_PATHS[0])
LOGO_PATH = REPO_DIR / "assets" / "logo_creuse.jpg"


def get_base64_image(image_path: Path) -> str:
    if not image_path.exists():
        return ""
    ext = image_path.suffix.lstrip(".").lower()
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:image/{mime};base64,{encoded}"


@st.cache_data
def load_catalog(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["titre"] = df["titre"].fillna("Titre sans nom").astype(str)
    df["auteur"] = df["auteur"].fillna("Auteur inconnu").astype(str)
    df["sujet"] = df["sujet"].fillna("").astype(str)
    return df


def get_cover_url(cover_id, size: str = "M") -> str:
    if pd.notna(cover_id) and str(cover_id).strip() != "":
        try:
            return f"https://covers.openlibrary.org/b/id/{int(float(cover_id))}-{size}.jpg"
        except ValueError:
            pass
    return "https://via.placeholder.com/240x360.png?text=Couverture+indisponible"


def format_note_lecteurs(livre: pd.Series) -> str:
    """Retourne uniquement la note moyenne et le nombre de votants (sans date)."""
    nb_votes = 0
    if pd.notna(livre.get("nb_notes")):
        try:
            nb_votes = int(float(livre["nb_notes"]))
        except (ValueError, TypeError):
            nb_votes = 0

    raw_note = livre.get("note_moyenne")
    note_val = None

    if pd.notna(raw_note):
        s_note = str(raw_note).strip()
        # Ignore les valeurs de type date (ex. 2026-06-03 00:00:00)
        if "-" not in s_note and "/" not in s_note and ":" not in s_note:
            try:
                val = float(s_note.replace(",", "."))
                if 0.0 <= val <= 5.0:
                    note_val = val
            except ValueError:
                note_val = None

    if note_val is not None and nb_votes > 0:
        return f"{note_val:.2f} / 5 ({nb_votes} votes)"
    if note_val is not None:
        return f"{note_val:.2f} / 5"
    if nb_votes > 0:
        return f"{nb_votes} votes"
    return "Non noté"


def render_book_details_content(livre: pd.Series) -> None:
    col_img, col_info = st.columns([1, 2], gap="large")

    with col_img:
        st.image(get_cover_url(livre.get("cover_id"), size="L"), use_container_width=True)
        dispo = "Oui" if livre.get("disponible_fr") == 1 else "Non renseignée"
        st.caption(f"🇫🇷 Édition française disponible : **{dispo}**")
        if pd.notna(livre.get("isbn13_fr")):
            st.caption(f"ISBN FR : `{livre['isbn13_fr']}`")
        elif pd.notna(livre.get("isbn13")):
            st.caption(f"ISBN : `{livre['isbn13']}`")

    with col_info:
        st.markdown(f"### {livre['titre']}")
        if pd.notna(livre.get("sous_titre")) and str(livre["sous_titre"]).strip():
            st.markdown(f"*{livre['sous_titre']}*")

        st.markdown(f"**Auteur :** {livre['auteur']}")
        if pd.notna(livre.get("co_auteur")) and str(livre["co_auteur"]).strip():
            st.markdown(f"**Co-auteur(s) :** {livre['co_auteur']}")

        m1, m2, m3 = st.columns(3)
        annee = (
            int(livre["annee_premiere_publication"])
            if pd.notna(livre.get("annee_premiere_publication"))
            else "—"
        )
        pages = (
            f"{int(livre['nb_pages_median'])} p."
            if pd.notna(livre.get("nb_pages_median"))
            else "—"
        )
        note = format_note_lecteurs(livre)
        m1.metric("1ʳᵉ publication", annee)
        m2.metric("Pagination médiane", pages)
        m3.metric("Note lecteurs", note)

        sujets_raw = str(livre.get("sujet", "")).strip()
        if sujets_raw:
            st.markdown("**Thèmes & mots-clés :**")
            tags = [t.strip() for t in sujets_raw.split(",") if t.strip()][:12]
            badges_html = "".join(f"<span class='tag-badge'>{t}</span>" for t in tags)
            st.markdown(badges_html, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("**Résumé :**")
        if pd.notna(livre.get("resume")) and str(livre["resume"]).strip():
            st.write(livre["resume"])
        else:
            st.info("Aucun résumé disponible pour cette œuvre dans le catalogue.")

        st.markdown("")
        if st.button("🔎 Trouver des livres similaires", type="primary", use_container_width=True):
            st.session_state["livre_selectionne"] = livre["titre"]
            st.session_state["work_id_selectionne"] = livre["work_id"]
            st.session_state["fiche_work_id"] = None
            st.rerun()


if hasattr(st, "dialog"):
    @st.dialog("📖 Fiche détaillée de l'œuvre", width="large")
    def ouvrir_modale_livre(livre: pd.Series) -> None:
        render_book_details_content(livre)
else:
    ouvrir_modale_livre = None


def titre_cliquable(titre: str, key: str) -> bool:
    """Affiche un titre cliquable (style 'tertiary' si disponible, sinon bouton standard)."""
    try:
        return st.button(titre, key=key, type="tertiary", use_container_width=True)
    except TypeError:
        return st.button(titre, key=key, use_container_width=True)


def afficher_rangee_livres(
    titre_section: str,
    sous_df: pd.DataFrame,
    cle_section: str,
    nb_livres: int = 4,
) -> None:
    df_valide = sous_df.dropna(subset=["cover_id"]).reset_index(drop=True)
    total_livres = len(df_valide)

    # En-tête de rangée + contrôles de défilement (◀ / ▶)
    col_titre, col_prev, col_page, col_next = st.columns([7, 0.7, 1.6, 0.7])
    with col_titre:
        st.subheader(titre_section)

    if total_livres == 0:
        st.info("Aucun livre trouvé pour cette catégorie.")
        st.divider()
        return

    total_pages = max(1, ceil(total_livres / nb_livres))
    page_key = f"page_{cle_section}"
    page_courante = st.session_state.get(page_key, 0)
    page_courante = min(max(0, page_courante), total_pages - 1)
    st.session_state[page_key] = page_courante

    with col_prev:
        if st.button("◀", key=f"prev_{cle_section}", disabled=(page_courante == 0)):
            st.session_state[page_key] = page_courante - 1
            st.rerun()

    with col_page:
        st.markdown(
            f"<div class='page-indicator'>Page {page_courante + 1} / {total_pages}</div>",
            unsafe_allow_html=True,
        )

    with col_next:
        if st.button("▶", key=f"next_{cle_section}", disabled=(page_courante >= total_pages - 1)):
            st.session_state[page_key] = page_courante + 1
            st.rerun()

    debut = page_courante * nb_livres
    fin = debut + nb_livres
    echantillon = df_valide.iloc[debut:fin]

    cols = st.columns(nb_livres)
    for idx, (col, (_, row)) in enumerate(zip(cols, echantillon.iterrows())):
        with col:
            st.image(get_cover_url(row["cover_id"], size="M"), use_container_width=True)
            if titre_cliquable(row["titre"], key=f"title_{cle_section}_{page_courante}_{idx}_{row['work_id']}"):
                st.session_state["fiche_work_id"] = row["work_id"]
                st.rerun()
            st.markdown(f"<div class='book-author'>{row['auteur']}</div>", unsafe_allow_html=True)
            if st.button(
                "📖 Voir la fiche",
                key=f"btn_{cle_section}_{page_courante}_{idx}_{row['work_id']}",
                use_container_width=True,
            ):
                st.session_state["fiche_work_id"] = row["work_id"]
                st.rerun()

    st.divider()


if not CSV_PATH.exists():
    st.error(f"Fichier introuvable : `{CSV_PATH}`")
    st.stop()

df = load_catalog(CSV_PATH)

# 4. Barre latérale
with st.sidebar:
    st.markdown("### 🔍 Rechercher")
    recherche = st.text_input(
        "Titre ou auteur",
        placeholder="Ex : Naruto, Vol de nuit...",
        label_visibility="collapsed",
    )
    st.markdown("---")

    if "menu_actif" not in st.session_state:
        st.session_state["menu_actif"] = "ACCUEIL"

    for onglet in ["ACCUEIL", "Profil", "À propos"]:
        if st.button(onglet, key=f"nav_{onglet}", type="tertiary", use_container_width=True):
            st.session_state["menu_actif"] = onglet
            st.rerun()

    menu = st.session_state["menu_actif"]
    

# 5. Bannière supérieure
logo_src = get_base64_image(LOGO_PATH)
logo_html = (
    f'<img src="{logo_src}" alt="Logo Médiathèques de la Creuse" class="banner-logo">'
    if logo_src
    else "📚"
)

st.markdown(
    f"""
    <div class="top-banner">
        <div class="banner-header">
            {logo_html}
            <div>
                <h1>Réseau des Médiathèques de la Creuse</h1>
                <p>Explorez le catalogue de {len(df):,} œuvres et découvrez vos prochaines lectures grâce à notre moteur de recommandation.</p>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 6. Contenu principal
if menu == "ACCUEIL":
    fiche_id = st.session_state.get("fiche_work_id")
    if fiche_id:
        match = df[df["work_id"] == fiche_id]
        if not match.empty:
            livre_clique = match.iloc[0]
            if ouvrir_modale_livre is not None:
                st.session_state["fiche_work_id"] = None
                ouvrir_modale_livre(livre_clique)
            else:
                with st.container(border=True):
                    col_head, col_close = st.columns([5, 1])
                    col_head.subheader("📖 Fiche détaillée de l'œuvre")
                    if col_close.button("✖ Fermer"):
                        st.session_state["fiche_work_id"] = None
                        st.rerun()
                    render_book_details_content(livre_clique)

    # Si l'utilisateur tape une nouvelle recherche, elle remplace un éventuel livre cliqué avant
    if recherche != st.session_state.get("derniere_recherche_barre", ""):
        st.session_state["derniere_recherche_barre"] = recherche
        st.session_state.pop("livre_selectionne", None)
        st.session_state.pop("work_id_selectionne", None)

    work_id_cible = st.session_state.get("work_id_selectionne")

    if recherche.strip() or work_id_cible:
        afficher_recommandations(df, query=recherche, work_id_cible=work_id_cible)

    df_sf = df[df["sujet"].str.contains("science fiction|post apocalyptic|dystopia", case=False, na=False)]
    afficher_rangee_livres("🚀 Science-Fiction", df_sf, cle_section="sf")

    df_romans = df[df["sujet"].str.contains("fiction|romans|romance|thriller|novels", case=False, na=False)]
    afficher_rangee_livres("📖 Romans", df_romans, cle_section="romans")

    df_bd_manga = df[df["sujet"].str.contains("comic books|manga|graphic novels|cartoons", case=False, na=False)]
    afficher_rangee_livres("💥 BD / Manga", df_bd_manga, cle_section="bd_manga")

    df_fr = df[df["sujet"].str.contains("french", case=False, na=False)]
    afficher_rangee_livres("🇫🇷 Littérature française", df_fr, cle_section="litt_fr")

elif menu == "Profil":
    afficher_profil(df)

elif menu == "À propos":
    st.header("ℹ️ À propos du projet")
    st.write(
        f"Outil de découverte et de recommandation développé par **VFGT Analytics** "
        f"pour le réseau des médiathèques de la Creuse sur un catalogue de **{len(df):,} œuvres**."
    )
