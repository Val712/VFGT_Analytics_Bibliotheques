import hmac

import pandas as pd
import streamlit as st


def _identifiants_valides(login: str, mot_de_passe: str) -> bool:
    """Compare la saisie avec les identifiants de .streamlit/secrets.toml."""
    try:
        admin = st.secrets["admin"]
        ok_login = hmac.compare_digest(login.encode(), str(admin["login"]).encode())
        ok_mdp = hmac.compare_digest(
            mot_de_passe.encode(), str(admin["mot_de_passe"]).encode()
        )
    except (KeyError, FileNotFoundError):
        st.error("Identifiants admin non configurés (fichier secrets.toml manquant).")
        return False
    return ok_login and ok_mdp


def _afficher_espace_admin(df: pd.DataFrame) -> None:
    st.subheader("Espace administrateur")

    c1, c2, c3 = st.columns(3)
    c1.metric("Œuvres au catalogue", f"{len(df):,}".replace(",", " "))
    c2.metric("Auteurs distincts", f"{df['auteur'].nunique():,}".replace(",", " "))
    if "note_moyenne" in df.columns and df["note_moyenne"].notna().any():
        c3.metric("Note moyenne", f"{df['note_moyenne'].mean():.2f} / 5")

    if "nb_lecteurs" in df.columns:
        st.markdown("**Top 10 des œuvres les plus lues**")
        top = (
            df.sort_values("nb_lecteurs", ascending=False)
            .head(10)[["titre", "auteur", "nb_lecteurs"]]
            .rename(columns={"titre": "Titre", "auteur": "Auteur", "nb_lecteurs": "Lecteurs"})
        )
        st.dataframe(top, hide_index=True, width="stretch")


def afficher_profil(df: pd.DataFrame) -> None:
    st.header("👤 Profil")

    if st.session_state.get("admin_connecte"):
        col_msg, col_btn = st.columns([4, 1])
        col_msg.success("Connecté en tant qu'administrateur")
        if col_btn.button("Se déconnecter"):
            st.session_state["admin_connecte"] = False
            st.rerun()
        _afficher_espace_admin(df)
        return

    st.info("Connecte-toi pour accéder à l'espace administrateur.")
    with st.form("login_admin"):
        login = st.text_input("Identifiant")
        mot_de_passe = st.text_input("Mot de passe", type="password")
        envoye = st.form_submit_button("Se connecter")

    if envoye:
        if _identifiants_valides(login, mot_de_passe):
            st.session_state["admin_connecte"] = True
            st.rerun()
        else:
            st.error("Identifiant ou mot de passe incorrect.")
