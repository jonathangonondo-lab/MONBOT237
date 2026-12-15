# -*- coding: utf-8 -*-
# ============================================================
# bot.py - Bot Telegram d'analyse football
# Render Web Service + Webhook. Tout reste en mémoire (rien n'est sauvegardé).
# ============================================================

import os
import re
import math
import time
import asyncio
import logging
import unicodedata
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
from groq import Groq
from tavily import TavilyClient
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

# ============================================================
# CONFIG
# ============================================================
logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger("bot")

BOT_TOKEN = os.getenv("BOT_TOKEN")
API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
PORT = int(os.getenv("PORT", "10000"))
RENDER_EXTERNAL_URL = (os.getenv("RENDER_EXTERNAL_URL") or "").rstrip("/")

TZ_NAME = "Africa/Douala"
TZ = ZoneInfo(TZ_NAME)

API_URL = "https://v3.football.api-sports.io"
GROQ_MODEL = "llama-3.3-70b-versatile"

# Paramètres du modèle
ELO_INIT = 1500
K_ELO = 30
HOME = 1.18
RHO = 0.13
DIVISEUR_ELO = 1600       # force de l'effet Elo sur les buts attendus
MAX_MATINAL = 12          # nombre max de matchs analysés à 7h
CACHE_DUREE = 6 * 3600    # cache des profils d'équipes : 6 heures

FINIS = {"FT", "AET", "PEN"}

# Ligues importantes (passent en premier)
LIGUES_PRIORITE = {
    39, 140, 135, 78, 61, 2, 3, 848, 88, 94, 12, 20, 6, 1, 4, 5, 9, 10,
    29, 30, 31, 32, 33, 34, 36, 45, 143, 137, 81, 66, 253, 71, 128, 307, 203,
}

CHAT_ID = None   # chat_id enregistré au /start (en mémoire seulement)
CACHE = {}       # team_id -> (heure, profil)


# ============================================================
# OUTILS
# ============================================================
def borner(x, bas, haut):
    return max(bas, min(haut, x))


def sans_accents(txt):
    return unicodedata.normalize("NFKD", txt).encode("ascii", "ignore").decode("ascii")


def pct(x):
    return str(round(x * 100)) + "%"


def decouper(texte, taille=3900):
    """Coupe un long texte en morceaux (limite Telegram : 4096 caractères)."""
    return [texte[i:i + taille] for i in range(0, len(texte), taille)]


# ============================================================
# API-FOOTBALL
# ============================================================
def api_get(chemin, params):
    """Appel API-Football. Renvoie la liste 'response' ou None en cas d'erreur."""
    try:
        headers = {
            "x-rapidapi-key": API_FOOTBALL_KEY or "",
            "x-rapidapi-host": "v3.football.api-sports.io",
        }
        r = requests.get(API_URL + chemin, headers=headers, params=params, timeout=20)
        data = r.json()
        if data.get("errors"):
            log.warning("API-Football erreurs: %s", data.get("errors"))
            return None
        return data.get("response")
    except Exception as e:
        log.error("api_get %s: %s", chemin, e)
        return None


def chercher_equipe(nom):
    """Cherche une équipe par son nom. Renvoie {'id', 'nom'} ou None."""
    try:
        propre = re.sub(r"[^A-Za-z0-9 ]", " ", sans_accents(nom)).strip()
        if len(propre) < 3:
            return None
        rep = api_get("/teams", {"search": propre})
        if not rep:
            return None
        for r in rep:
            if r["team"]["name"].lower() == propre.lower():
                return {"id": r["team"]["id"], "nom": r["team"]["name"]}
        t = rep[0]["team"]
        return {"id": t["id"], "nom": t["name"]}
    except Exception as e:
        log.error("chercher_equipe: %s", e)
        return None


def prochain_match(team_id):
    """Prochain match d'une équipe. Renvoie (dom, ext) ou None."""
    try:
        rep = api_get("/fixtures", {"team": team_id, "next": 1, "timezone": TZ_NAME})
        if not rep:
            return None
        t = rep[0]["teams"]
        return (
            {"id": t["home"]["id"], "nom": t["home"]["name"]},
            {"id": t["away"]["id"], "nom": t["away"]["name"]},
        )
    except Exception as e:
        log.error("prochain_match: %s", e)
        return None


def matchs_du_jour():
    """Matchs du jour (Africa/Douala) : ligues importantes d'abord, puis par heure."""
    aujourdhui = datetime.now(TZ).strftime("%Y-%m-%d")
    fx = api_get("/fixtures", {"date": aujourdhui, "timezone": TZ_NAME}) or []
    fx.sort(key=lambda f: (0 if f["league"]["id"] in LIGUES_PRIORITE else 1,
                           f["fixture"]["timestamp"]))
    return fx


def heure_match(f):
    return datetime.fromtimestamp(f["fixture"]["timestamp"], TZ).strftime("%H:%M")


# ============================================================
# MODELE (Elo + xG + Poisson Dixon-Coles)
# ============================================================
def profil_equipe(team_id):
    """Elo + xG d'une équipe sur ses 5 derniers matchs. Renvoie None si pas de données."""
    try:
        c = CACHE.get(team_id)
        if c and time.time() - c[0] < CACHE_DUREE:
            return c[1]

        matchs = api_get("/fixtures", {"team": team_id, "last": 5}) or []
        matchs = sorted(matchs, key=lambda m: m["fixture"]["timestamp"])

        elo = ELO_INIT
        buts_pour = 0
        buts_contre = 0
        nb = 0
        for m in matchs:
            try:
                if m["fixture"]["status"]["short"] not in FINIS:
                    continue
                gh = m["goals"]["home"]
                gv = m["goals"]["away"]
                if gh is None or gv is None:
                    continue
                est_dom = m["teams"]["home"]["id"] == team_id
                mes = gh if est_dom else gv
                adv = gv if est_dom else gh
                if mes > adv:
                    resultat = 1.0
                elif mes == adv:
                    resultat = 0.5
                else:
                    resultat = 0.0
                attendu = 1 / (1 + 10 ** ((1500 - elo) / 400))
                elo = elo + K_ELO * (resultat - attendu)
                buts_pour += mes
                buts_contre += adv
                nb += 1
            except Exception:
                continue

        if nb == 0:
            return None

        xg_for = borner(buts_pour / nb, 0.25, 3.8)
        xg_against = borner((buts_contre / nb) * 0.9 + 0.35, 0.25, 3.8)
        profil = {
            "elo": round(elo, 1),
            "xg_for": round(xg_for, 2),
            "xg_against": round(xg_against, 2),
        }
        CACHE[team_id] = (time.time(), profil)
        return profil
    except Exception as e:
        log.error("profil_equipe %s: %s", team_id, e)
        return None


def _poisson(k, lam):
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def _tau(i, j, ld, le):
    """Correction Dixon-Coles pour les scores 0-0, 0-1, 1-0 et 1-1."""
    if i == 0 and j == 0:
        return 1 + ld * le * RHO
    if i == 0 and j == 1:
        return 1 - ld * RHO
    if i == 1 and j == 0:
        return 1 - le * RHO
    if i == 1 and j == 1:
        return 1 + RHO
    return 1.0


def modele(pd, pe):
    """Calcule les buts attendus et les probabilités du match."""
    f_elo = 10 ** ((pd["elo"] - pe["elo"]) / DIVISEUR_ELO)
    lam_d = borner(((pd["xg_for"] + pe["xg_against"]) / 2) * HOME * f_elo, 0.2, 4.0)
    lam_e = borner(((pe["xg_for"] + pd["xg_against"]) / 2) / f_elo, 0.2, 4.0)

    grille = {}
    total = 0.0
    for i in range(6):
        for j in range(6):
            p = _poisson(i, lam_d) * _poisson(j, lam_e) * max(0.0, _tau(i, j, lam_d, lam_e))
            grille[(i, j)] = p
            total += p
    for k in grille:
        grille[k] = grille[k] / total

    p_dom = sum(p for (i, j), p in grille.items() if i > j)
    p_nul = sum(p for (i, j), p in grille.items() if i == j)
    p_ext = sum(p for (i, j), p in grille.items() if i < j)
    p_over = sum(p for (i, j), p in grille.items() if i + j >= 3)
    p_btts = sum(p for (i, j), p in grille.items() if i >= 1 and j >= 1)
    meilleur = max(grille, key=grille.get)

    return {
        "lam_d": round(lam_d, 2),
        "lam_e": round(lam_e, 2),
        "p_dom": p_dom,
        "p_nul": p_nul,
        "p_ext": p_ext,
        "p_over": p_over,
        "p_btts": p_btts,
        "score": str(meilleur[0]) + "-" + str(meilleur[1]),
        "p_score": grille[meilleur],
    }


# ============================================================
# TAVILY (recherche web)
# ============================================================
def recherche_web(a, b):
    """Infos web récentes. Renvoie '' si ça échoue (le bot continue sans)."""
    try:
        client = TavilyClient(api_key=TAVILY_API_KEY)
        rep = client.search(
            query=a + " vs " + b + " blessures suspendus compo probable forme",
            max_results=4,
        )
        res = (rep.get("results") or [])[:4]
        lignes = []
        for r in res:
            titre = r.get("title", "")
            contenu = (r.get("content") or "")[:350]
            lignes.append("- " + titre + " : " + contenu)
        return "\n".join(lignes)
    except Exception as e:
        log.error("Tavily: %s", e)
        return ""


# ============================================================
# GROQ (IA)
# ============================================================
SYSTEME_GROQ = (
    "Tu es un analyste football. Tu parles en français simple et direct, "
    "style Afrique (Cameroun, Douala), comme un grand frère qui s'y connaît. "
    "Tu fais de l'analyse de jeu uniquement. Tu ne parles JAMAIS de paris, de cotes, "
    "d'argent ou de bookmakers. Tu n'inventes pas d'infos."
)


def appel_groq(prompt):
    """Appelle Groq. Renvoie le texte ou None si erreur."""
    try:
        client = Groq(api_key=GROQ_API_KEY)
        rep = client.chat.completions.create(
            model=GROQ_MODEL,
            temperature=0.4,
            max_tokens=600,
            messages=[
                {"role": "system", "content": SYSTEME_GROQ},
                {"role": "user", "content": prompt},
            ],
        )
        return rep.choices[0].message.content.strip()
    except Exception as e:
        log.error("Groq: %s", e)
        return None


def analyse_groq(a, b, pd, pe, m, web):
    infos_web = web if web else "Aucune info web trouvée."
    prompt = (
        "Match : " + a + " (domicile) vs " + b + " (extérieur)\n"
        "Elo : " + str(pd["elo"]) + " vs " + str(pe["elo"]) + "\n"
        "xG : " + str(pd["xg_for"]) + " vs " + str(pe["xg_for"]) + "\n"
        "Buts attendus : " + str(m["lam_d"]) + " - " + str(m["lam_e"]) + "\n"
        "Probabilités : victoire " + a + " " + pct(m["p_dom"])
        + ", nul " + pct(m["p_nul"])
        + ", victoire " + b + " " + pct(m["p_ext"]) + "\n"
        "Score probable : " + m["score"] + " (" + pct(m["p_score"]) + ")"
        + ", Over 2.5 : " + pct(m["p_over"]) + ", BTTS : " + pct(m["p_btts"]) + "\n\n"
        "Infos web récentes :\n" + infos_web + "\n\n"
        "Consigne : fais une analyse en 8 lignes max : forme des équipes, blessés ou "
        "suspendus SEULEMENT s'ils sont cités dans les infos web, points clés du match, "
        "puis ton avis final sur le résultat le plus probable. "
        "Mélange les chiffres et les infos web."
    )
    rep = appel_groq(prompt)
    if rep:
        return rep
    return "Analyse IA indisponible pour le moment. Regarde les chiffres ci-dessus."


# ============================================================
# LOGIQUE : /prono, /matchs, envoi de 7h
# ============================================================
def faire_prono(texte):
    """Analyse complète. Accepte 'Equipe A vs Equipe B' ou juste 'Equipe' (prochain match)."""
    parts = re.split(r"\s+vs\.?\s+", texte.strip(), flags=re.IGNORECASE)

    if len(parts) == 2 and parts[0].strip() and parts[1].strip():
        ta = chercher_equipe(parts[0].strip())
        if not ta:
            return "❌ Je ne trouve pas l'équipe « " + parts[0].strip() + " ». Vérifie l'orthographe."
        tb = chercher_equipe(parts[1].strip())
        if not tb:
            return "❌ Je ne trouve pas l'équipe « " + parts[1].strip() + " ». Vérifie l'orthographe."
    elif len(parts) == 1 and parts[0].strip():
        t = chercher_equipe(parts[0].strip())
        if not t:
            return "❌ Je ne trouve pas l'équipe « " + parts[0].strip() + " ». Vérifie l'orthographe."
        duel = prochain_match(t["id"])
        if not duel:
            return "❌ Je ne trouve pas de prochain match pour " + t["nom"] + "."
        ta, tb = duel
    else:
        return ("⚠️ Format : /prono Equipe vs Equipe\n"
                "Exemple : /prono Real Madrid vs Arsenal\n"
                "Ou juste : /prono Arsenal (son prochain match)")

    pd = profil_equipe(ta["id"])
    pe = profil_equipe(tb["id"])
    if not pd or not pe:
        return "❌ Pas assez de données récentes pour une de ces équipes."

    m = modele(pd, pe)
    web = recherche_web(ta["nom"], tb["nom"])
    analyse = analyse_groq(ta["nom"], tb["nom"], pd, pe, m, web)

    return (
        "⚽ " + ta["nom"] + " vs " + tb["nom"] + "\n\n"
        "📊 Elo : " + str(round(pd["elo"])) + " - " + str(round(pe["elo"])) + "\n"
        "🎯 xG : " + str(pd["xg_for"]) + " - " + str(pe["xg_for"]) + "\n"
        "⚽ Buts attendus : " + str(m["lam_d"]) + " - " + str(m["lam_e"]) + "\n\n"
        "🏆 Victoire Dom : " + pct(m["p_dom"]) + "\n"
        "🤝 Nul : " + pct(m["p_nul"]) + "\n"
        "🏆 Victoire Ext : " + pct(m["p_ext"]) + "\n\n"
        "🔢 Score probable : " + m["score"] + " (" + pct(m["p_score"]) + ")\n"
        "📈 Over 2.5 : " + pct(m["p_over"]) + "\n"
        "🤝 BTTS : " + pct(m["p_btts"]) + "\n\n"
        "🧠 ANALYSE GROQ :\n" + analyse
    )


def texte_matchs():
    fx = matchs_du_jour()
    if not fx:
        return "😴 Aucun match trouvé aujourd'hui."
    lignes = ["📅 MATCHS DU JOUR (heure Douala)\n"]
    for f in fx[:12]:
        lignes.append(
            "🕒 " + heure_match(f) + " | 🏆 " + f["league"]["name"] + "\n"
            "   " + f["teams"]["home"]["name"] + " vs " + f["teams"]["away"]["name"]
        )
    return "\n".join(lignes)


def construire_top3():
    """Analyse les matchs du jour (sans Groq) et garde les 3 plus sûrs. None si rien."""
    fx = [f for f in matchs_du_jour() if f["fixture"]["status"]["short"] == "NS"]
    fx = fx[:MAX_MATINAL]
    if not fx:
        return None

    items = []
    for f in fx:
        try:
            dom = f["teams"]["home"]
            ext = f["teams"]["away"]
            pd = profil_equipe(dom["id"])
            pe = profil_equipe(ext["id"])
            if not pd or not pe:
                continue
            m = modele(pd, pe)
            meilleur = max(m["p_dom"], m["p_nul"], m["p_ext"])
            if meilleur == m["p_dom"]:
                choix = "Victoire " + dom["name"]
            elif meilleur == m["p_nul"]:
                choix = "Match nul"
            else:
                choix = "Victoire " + ext["name"]
            if meilleur >= 0.68:
                etiq = "🟢 Très sûr"
            elif meilleur >= 0.50:
                etiq = "🟡 Moyen"
            else:
                etiq = "🔴 Risqué"
            bloc = (
                etiq + " | " + heure_match(f) + " | " + f["league"]["name"] + "\n"
                "   " + dom["name"] + " vs " + ext["name"] + "\n"
                "   👉 " + choix + " (" + pct(meilleur) + ")\n"
                "   🔢 Score probable : " + m["score"]
                + " | 📈 Over 2.5 : " + pct(m["p_over"])
            )
            items.append((meilleur, bloc))
        except Exception as e:
            log.warning("top3 match: %s", e)

    if not items:
        return None
    items.sort(key=lambda x: x[0], reverse=True)
    top = items[:3]
    medailles = ["🥇", "🥈", "🥉"]
    blocs = []
    for n, (_, bloc) in enumerate(top):
        blocs.append(medailles[n] + " " + bloc)
    return (
        "☀️ LES 3 MEILLEURES ANALYSES DU JOUR\n\n"
        + "\n\n".join(blocs)
        + "\n\nℹ️ Ce sont des analyses chiffrées, pas des certitudes."
    )


# ============================================================
# BOT TELEGRAM
# ============================================================
async def repondre(update, texte):
    """Envoie un texte (en plusieurs morceaux si c'est long)."""
    for morceau in decouper(texte):
        try:
            await update.message.reply_text(morceau)
        except Exception as e:
            log.error("repondre: %s", e)


async def verif(update):
    """Seul le chat enregistré au /start peut utiliser le bot."""
    if CHAT_ID is None:
        await update.message.reply_text("Tape d'abord /start 🙏")
        return False
    return update.effective_chat.id == CHAT_ID


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    global CHAT_ID
    try:
        cid = update.effective_chat.id
        if CHAT_ID is None:
            CHAT_ID = cid
        elif CHAT_ID != cid:
            return
        await update.message.reply_text(
            "👋 Bienvenue patron ! Je suis ton bot d'analyse football ⚽\n\n"
            "Voici ce que je sais faire :\n"
            "/prono Equipe vs Equipe → analyse complète\n"
            "/matchs → matchs du jour\n"
            "/aide → explication des commandes\n\n"
            "☀️ Chaque matin à 7h (heure Douala), je t'envoie les 3 meilleures analyses du jour."
        )
    except Exception as e:
        log.error("start: %s", e)


async def cmd_aide(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if not await verif(update):
            return
        await update.message.reply_text(
            "📖 LES COMMANDES\n\n"
            "/start → réveille le bot et enregistre ton chat\n\n"
            "/prono Equipe vs Equipe → Elo, xG, buts attendus, % victoire/nul, "
            "score probable, Over 2.5, BTTS + analyse IA.\n"
            "Exemple : /prono Real Madrid vs Arsenal\n"
            "Tu peux aussi écrire juste une équipe : /prono Arsenal\n\n"
            "/matchs → les matchs d'aujourd'hui (12 max) avec heure et ligue\n\n"
            "/aide → ce message\n\n"
            "☀️ Chaque matin à 7h, j'envoie les 3 meilleures analyses du jour."
        )
    except Exception as e:
        log.error("aide: %s", e)


async def cmd_prono(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if not await verif(update):
            return
        texte = " ".join(context.args or [])
        if not texte.strip():
            await update.message.reply_text(
                "⚠️ Format : /prono Equipe vs Equipe\nExemple : /prono Real Madrid vs Arsenal")
            return
        await update.message.reply_text("⏳ J'analyse le match, patiente un peu...")
        try:
            res = await asyncio.to_thread(faire_prono, texte)
        except Exception as e:
            log.error("prono: %s", e)
            res = "❌ Oups, problème pendant l'analyse. Réessaie dans un instant."
        await repondre(update, res)
    except Exception as e:
        log.error("cmd_prono: %s", e)


async def cmd_matchs(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if not await verif(update):
            return
        try:
            res = await asyncio.to_thread(texte_matchs)
        except Exception as e:
            log.error("matchs: %s", e)
            res = "❌ Impossible de récupérer les matchs pour le moment."
        await repondre(update, res)
    except Exception as e:
        log.error("cmd_matchs: %s", e)


async def envoi_matinal(app):
    """Tâche de 7h00 (Africa/Douala) : envoie les 3 meilleures analyses du jour."""
    try:
        if CHAT_ID is None:
            return
        texte = await asyncio.to_thread(construire_top3)
        if not texte:
            return  # aucun match : on n'envoie rien
        for morceau in decouper(texte):
            await app.bot.send_message(chat_id=CHAT_ID, text=morceau)
    except Exception as e:
        log.error("envoi_matinal: %s", e)


async def erreur_globale(update, context):
    log.error("Erreur non gérée: %s", context.error)


async def post_init(app: Application):
    """Démarre le planificateur de 7h00 une fois le bot lancé."""
    try:
        scheduler = AsyncIOScheduler(timezone=TZ_NAME)
        scheduler.add_job(
            envoi_matinal,
            CronTrigger(hour=7, minute=0, timezone=TZ_NAME),
            args=[app],
            misfire_grace_time=3600,
        )
        scheduler.start()
        log.info("Planificateur 7h00 (%s) démarré.", TZ_NAME)
    except Exception as e:
        log.error("scheduler: %s", e)


def main():
    if not BOT_TOKEN:
        raise SystemExit("BOT_TOKEN manquant")
    if not RENDER_EXTERNAL_URL:
        raise SystemExit("RENDER_EXTERNAL_URL manquant")

    app = Application.builder().token(BOT_TOKEN).post_init(post_init).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("aide", cmd_aide))
    app.add_handler(CommandHandler("prono", cmd_prono))
    app.add_handler(CommandHandler("matchs", cmd_matchs))
    app.add_error_handler(erreur_globale)

    app.run_webhook(
        listen="0.0.0.0",
        port=PORT,
        url_path=BOT_TOKEN,
        webhook_url=RENDER_EXTERNAL_URL + "/" + BOT_TOKEN,
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()
