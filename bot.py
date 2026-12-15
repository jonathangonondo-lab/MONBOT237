# -*- coding: utf-8 -*-
# ============================================================
# bot.py - Bot Telegram d'analyse football (Render Web Service + Webhook)
# ============================================================

import os
import io
import re
import json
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
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseUpload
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
GOOGLE_CREDENTIALS_JSON = os.getenv("GOOGLE_CREDENTIALS_JSON")
GOOGLE_DRIVE_FOLDER_ID = os.getenv("GOOGLE_DRIVE_FOLDER_ID")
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
MAX_MATINAL = 10          # max de matchs analysés à 7h (pour économiser l'API)
CACHE_DUREE = 6 * 3600    # cache simple des profils d'équipes (6h)

FINIS = {"FT", "AET", "PEN"}

# Ligues prioritaires (affichées en premier)
LIGUES_PRIORITE = {
    39, 140, 135, 78, 61, 2, 3, 848, 88, 94, 12, 20, 6, 1, 4, 5, 9, 10,
    29, 30, 31, 32, 33, 34, 36, 45, 143, 137, 81, 66, 253, 71, 128, 307, 203,
}

CHAT_ID = None   # chat_id du premier /start
CACHE = {}       # cache simple : team_id -> (timestamp, profil)


# ============================================================
# OUTILS
# ============================================================
def _f(x, d=None):
    """Convertit en float, sinon renvoie la valeur par défaut."""
    try:
        return float(x)
    except Exception:
        return d


def _g(dico, *cles):
    """Lecture sûre dans un dictionnaire imbriqué."""
    cur = dico
    for c in cles:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(c)
    return cur


def borner(x, bas, haut):
    return max(bas, min(haut, x))


def sans_accents(txt):
    return unicodedata.normalize("NFKD", txt).encode("ascii", "ignore").decode("ascii")


def nettoyer(nom):
    """Nom propre pour fichier Drive."""
    return re.sub(r"[^A-Za-z0-9]+", "_", sans_accents(nom)).strip("_")


def pct(x):
    return f"{x * 100:.0f}%"


# ============================================================
# API-FOOTBALL
# ============================================================
def api_get(chemin, params):
    """Appel API-Football. Renvoie 'response' ou None si erreur."""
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
    """Cherche une équipe par nom. Renvoie {'id','nom'} ou None."""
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


def matchs_du_jour():
    """Matchs du jour (Africa/Douala), prioritaires d'abord, puis par heure."""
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
def calcul_elo(matchs, team_id):
    """Elo sur les 5 derniers matchs (du plus ancien au plus récent)."""
    elo = ELO_INIT
    for m in matchs:
        try:
            if m["fixture"]["status"]["short"] not in FINIS:
                continue
            gh, ga = m["goals"]["home"], m["goals"]["away"]
            if gh is None or ga is None:
                continue
            est_dom = m["teams"]["home"]["id"] == team_id
            mes, adv = (gh, ga) if est_dom else (ga, gh)
            res = 1.0 if mes > adv else (0.5 if mes == adv else 0.0)
            attendu = 1 / (1 + 10 ** ((1500 - elo) / 400))
            elo += K_ELO * (res - attendu)
        except Exception:
            continue
    return elo


def profil_equipe(team_id):
    """Elo + xG pour une équipe (avec petit cache 6h). None si aucune donnée."""
    try:
        c = CACHE.get(team_id)
        if c and time.time() - c[0] < CACHE_DUREE:
            return c[1]

        matchs = api_get("/fixtures", {"team": team_id, "last": 5}) or []
        matchs = sorted(matchs, key=lambda m: m["fixture"]["timestamp"])
        elo = calcul_elo(matchs, team_id)

        # Buts moyens sur les 5 derniers matchs (plan B si pas de stats)
        gf = ga = n = 0
        for m in matchs:
            gh, gv = m["goals"]["home"], m["goals"]["away"]
            if gh is None or gv is None:
                continue
            est_dom = m["teams"]["home"]["id"] == team_id
            gf += gh if est_dom else gv
            ga += gv if est_dom else gh
            n += 1
        moy_pour5 = gf / n if n else None
        moy_contre5 = ga / n if n else None

        # Stats de la saison (ligue du match le plus récent)
        stats = None
        vus = []
        for m in reversed(matchs):
            cle = (m["league"]["id"], m["league"]["season"])
            if cle in vus:
                continue
            if len(vus) >= 2:
                break
            vus.append(cle)
            s = api_get("/teams/statistics",
                        {"team": team_id, "league": cle[0], "season": cle[1]})
            if isinstance(s, dict) and (_f(_g(s, "fixtures", "played", "total"), 0) > 0):
                stats = s
                break

        buts_pour = _f(_g(stats, "goals", "for", "average", "total")) if stats else None
        buts_contre = _f(_g(stats, "goals", "against", "average", "total")) if stats else None
        if buts_pour is None:
            buts_pour = moy_pour5
        if buts_contre is None:
            buts_contre = moy_contre5
        if buts_pour is None or buts_contre is None:
            return None  # aucune donnée exploitable

        # xG attaque : tirs (si dispo dans les stats) puis moyenne avec les buts
        tirs = _f(_g(stats, "shots", "total")) if stats else None
        cadres = _f(_g(stats, "shots", "on")) if stats else None
        if tirs is not None and cadres is not None and tirs >= cadres:
            xg_tirs = (cadres * 0.35) + ((tirs - cadres) * 0.08) + 0.25
            xg_for = (xg_tirs + buts_pour) / 2
        else:
            xg_for = buts_pour
        xg_against = (buts_contre * 0.9) + 0.35

        profil = {
            "elo": round(elo, 1),
            "xg_for": round(borner(xg_for, 0.25, 3.8), 2),
            "xg_against": round(borner(xg_against, 0.25, 3.8), 2),
        }
        CACHE[team_id] = (time.time(), profil)
        return profil
    except Exception as e:
        log.error("profil_equipe %s: %s", team_id, e)
        return None


def _pois(k, lam):
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def _tau(i, j, ld, le):
    """Correction Dixon-Coles (0-0, 0-1, 1-0, 1-1).
    Avec rho=0.13 on augmente 0-0 et 1-1, on réduit 0-1 et 1-0."""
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
    """Calcule lambdas et probabilités à partir des profils dom / ext."""
    f_elo = 10 ** ((pd["elo"] - pe["elo"]) / DIVISEUR_ELO)
    lam_d = borner(((pd["xg_for"] + pe["xg_against"]) / 2) * HOME * f_elo, 0.2, 4.0)
    lam_e = borner(((pe["xg_for"] + pd["xg_against"]) / 2) / f_elo, 0.2, 4.0)

    grille, total = {}, 0.0
    for i in range(6):
        for j in range(6):
            p = _pois(i, lam_d) * _pois(j, lam_e) * max(0.0, _tau(i, j, lam_d, lam_e))
            grille[(i, j)] = p
            total += p
    for k in grille:
        grille[k] /= total

    p_dom = sum(p for (i, j), p in grille.items() if i > j)
    p_nul = sum(p for (i, j), p in grille.items() if i == j)
    p_ext = sum(p for (i, j), p in grille.items() if i < j)
    p_over = sum(p for (i, j), p in grille.items() if i + j >= 3)
    p_btts = sum(p for (i, j), p in grille.items() if i >= 1 and j >= 1)
    meilleur = max(grille, key=grille.get)

    return {
        "lam_d": round(lam_d, 2), "lam_e": round(lam_e, 2),
        "p_dom": p_dom, "p_nul": p_nul, "p_ext": p_ext,
        "p_over": p_over, "p_btts": p_btts,
        "score": f"{meilleur[0]}-{meilleur[1]}", "p_score": grille[meilleur],
    }


# ============================================================
# TAVILY (recherche web)
# ============================================================
def recherche_web(a, b):
    """Infos web récentes. Renvoie '' si échec (le bot continue)."""
    try:
        client = TavilyClient(api_key=TAVILY_API_KEY)
        rep = client.search(query=f"{a} vs {b} blessures suspendus compo probable forme",
                            max_results=4)
        res = (rep.get("results") or [])[:4]
        return "\n".join(f"- {r.get('title', '')}: {(r.get('content') or '')[:350]}" for r in res)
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


def appel_groq(user_prompt):
    try:
        client = Groq(api_key=GROQ_API_KEY)
        rep = client.chat.completions.create(
            model=GROQ_MODEL,
            temperature=0.4,
            max_tokens=600,
            messages=[
                {"role": "system", "content": SYSTEME_GROQ},
                {"role": "user", "content": user_prompt},
            ],
        )
        return rep.choices[0].message.content.strip()
    except Exception as e:
        log.error("Groq: %s", e)
        return None


def groq_prono(a, b, pd, pe, m, web):
    prompt = (
        f"Match : {a} (domicile) vs {b} (extérieur)\n"
        f"Elo : {pd['elo']} vs {pe['elo']}\n"
        f"xG : {pd['xg_for']} vs {pe['xg_for']}\n"
        f"Buts attendus : {m['lam_d']} - {m['lam_e']}\n"
        f"Probas : Victoire {a} {pct(m['p_dom'])}, Nul {pct(m['p_nul'])}, "
        f"Victoire {b} {pct(m['p_ext'])}\n"
        f"Score probable : {m['score']} ({pct(m['p_score'])}), "
        f"Over 2.5 : {pct(m['p_over'])}, BTTS : {pct(m['p_btts'])}\n\n"
        f"Infos web récentes :\n{web or 'Aucune info web trouvée.'}\n\n"
        "Consigne : fais une analyse en 8 lignes max : forme des équipes, blessés/suspendus "
        "SEULEMENT s'ils sont cités dans les infos web, points clés du match, puis ton avis "
        "final sur le résultat le plus probable. Mélange les chiffres et les infos web."
    )
    rep = appel_groq(prompt)
    return rep or "Analyse IA indisponible pour le moment. Regarde les chiffres ci-dessus."


# ============================================================
# GOOGLE DRIVE
# ============================================================
SCOPES = ["https://www.googleapis.com/auth/drive"]


def drive_service():
    infos = json.loads(GOOGLE_CREDENTIALS_JSON, strict=False)
    creds = service_account.Credentials.from_service_account_info(infos, scopes=SCOPES)
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def drive_trouver(service, nom):
    """Renvoie l'id du fichier 'nom' dans le dossier, ou None."""
    q = f"name = '{nom}' and '{GOOGLE_DRIVE_FOLDER_ID}' in parents and trashed = false"
    rep = service.files().list(
        q=q, fields="files(id, name)", pageSize=5,
        supportsAllDrives=True, includeItemsFromAllDrives=True,
    ).execute()
    fichiers = rep.get("files", [])
    return fichiers[0]["id"] if fichiers else None


def drive_sauver_json(nom, data):
    """Crée ou met à jour un JSON dans le dossier Drive. True si OK."""
    try:
        service = drive_service()
        corps = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        media = MediaIoBaseUpload(io.BytesIO(corps), mimetype="application/json", resumable=False)
        fid = drive_trouver(service, nom)
        if fid:
            service.files().update(fileId=fid, media_body=media, supportsAllDrives=True).execute()
        else:
            service.files().create(
                body={"name": nom, "parents": [GOOGLE_DRIVE_FOLDER_ID]},
                media_body=media, fields="id", supportsAllDrives=True,
            ).execute()
        return True
    except Exception as e:
        log.error("Drive sauvegarde: %s", e)
        return False


def drive_lire_fichier(service, fid):
    contenu = service.files().get_media(fileId=fid, supportsAllDrives=True).execute()
    return json.loads(contenu.decode("utf-8"))


def drive_lister_analyses():
    """Lit toutes les analyses (JSON) du dossier. Renvoie une liste de dicts."""
    analyses = []
    try:
        service = drive_service()
        token = None
        fichiers = []
        for _ in range(2):  # max 2 pages = 200 fichiers
            rep = service.files().list(
                q=f"'{GOOGLE_DRIVE_FOLDER_ID}' in parents and trashed = false",
                pageSize=100, orderBy="name desc",
                fields="nextPageToken, files(id, name)",
                supportsAllDrives=True, includeItemsFromAllDrives=True,
                pageToken=token,
            ).execute()
            fichiers += rep.get("files", [])
            token = rep.get("nextPageToken")
            if not token:
                break
        for f in fichiers:
            nom = f["name"]
            if nom.startswith("_") or not nom.endswith(".json"):
                continue
            try:
                d = drive_lire_fichier(service, f["id"])
                if "equipes" in d and "probas" in d:
                    d["_nom"] = nom
                    analyses.append(d)
            except Exception as e:
                log.warning("Lecture %s: %s", nom, e)
    except Exception as e:
        log.error("Drive lecture: %s", e)
    return analyses


def sauver_chat_id(cid):
    return drive_sauver_json("_config_chat_id.json", {"chat_id": cid})


def charger_chat_id():
    """Recharge le chat_id depuis Drive (ou variable CHAT_ID en secours)."""
    try:
        service = drive_service()
        fid = drive_trouver(service, "_config_chat_id.json")
        if fid:
            return int(drive_lire_fichier(service, fid)["chat_id"])
    except Exception as e:
        log.warning("charger_chat_id: %s", e)
    env = os.getenv("CHAT_ID")
    return int(env) if env and env.lstrip("-").isdigit() else None


# ============================================================
# LOGIQUE /prono, /matchs, /stat, envoi 7h
# ============================================================
def pipeline_prono(nom_a, nom_b):
    ta = chercher_equipe(nom_a)
    if not ta:
        return {"texte": f"❌ Je ne trouve pas l'équipe « {nom_a} ». Vérifie l'orthographe."}
    tb = chercher_equipe(nom_b)
    if not tb:
        return {"texte": f"❌ Je ne trouve pas l'équipe « {nom_b} ». Vérifie l'orthographe."}

    pd = profil_equipe(ta["id"])
    pe = profil_equipe(tb["id"])
    if not pd or not pe:
        return {"texte": "❌ Pas assez de données récentes pour une de ces équipes."}

    m = modele(pd, pe)
    web = recherche_web(ta["nom"], tb["nom"])
    analyse = groq_prono(ta["nom"], tb["nom"], pd, pe, m, web)

    texte = (
        f"⚽ {ta['nom']} vs {tb['nom']}\n\n"
        f"📊 Elo : {pd['elo']:.0f} - {pe['elo']:.0f}\n"
        f"🎯 xG : {pd['xg_for']} - {pe['xg_for']}\n"
        f"⚽ Buts attendus : {m['lam_d']} - {m['lam_e']}\n\n"
        f"🏆 Victoire Dom : {pct(m['p_dom'])}\n"
        f"🤝 Nul : {pct(m['p_nul'])}\n"
        f"🏆 Victoire Ext : {pct(m['p_ext'])}\n\n"
        f"🔢 Score probable : {m['score']} ({pct(m['p_score'])})\n"
        f"📈 Over 2.5 : {pct(m['p_over'])}\n"
        f"🤝 BTTS : {pct(m['p_btts'])}\n\n"
        f"🧠 ANALYSE GROQ :\n{analyse}"
    )

    # Sauvegarde Drive (sans jamais planter)
    date = datetime.now(TZ).strftime("%Y-%m-%d")
    data = {
        "date": date,
        "equipes": {"dom": ta, "ext": tb},
        "elo": {"dom": pd["elo"], "ext": pe["elo"]},
        "xg": {"dom": pd["xg_for"], "ext": pe["xg_for"]},
        "lambdas": {"dom": m["lam_d"], "ext": m["lam_e"]},
        "probas": {
            "dom": round(m["p_dom"], 4), "nul": round(m["p_nul"], 4),
            "ext": round(m["p_ext"], 4), "over25": round(m["p_over"], 4),
            "btts": round(m["p_btts"], 4),
        },
        "score_predit": m["score"],
        "pronostic_groq": analyse,
        "score_reel": None,
    }
    nom_fichier = f"{date}_{nettoyer(ta['nom'])}_vs_{nettoyer(tb['nom'])}.json"
    ok = drive_sauver_json(nom_fichier, data)
    texte += "\n\n💾 Sauvegardé dans Drive ✅" if ok else "\n\n⚠️ Drive indisponible : analyse non sauvegardée."
    return {"texte": texte}


def texte_matchs():
    fx = matchs_du_jour()
    if not fx:
        return "😴 Aucun match trouvé aujourd'hui."
    lignes = ["📅 MATCHS DU JOUR (heure Douala)\n"]
    for f in fx[:12]:
        lignes.append(
            f"🕒 {heure_match(f)} | 🏆 {f['league']['name']}\n"
            f"   {f['teams']['home']['name']} vs {f['teams']['away']['name']}"
        )
    return "\n".join(lignes)


def construire_matinal():
    """Analyse du jour sans Groq, triée du moins risqué au plus risqué."""
    fx = [f for f in matchs_du_jour() if f["fixture"]["status"]["short"] == "NS"]
    fx = fx[:MAX_MATINAL]
    if not fx:
        return None
    items = []
    for f in fx:
        try:
            dom, ext = f["teams"]["home"], f["teams"]["away"]
            pd, pe = profil_equipe(dom["id"]), profil_equipe(ext["id"])
            if not pd or not pe:
                continue
            m = modele(pd, pe)
            meilleur = max(m["p_dom"], m["p_nul"], m["p_ext"])
            if meilleur == m["p_dom"]:
                choix = f"Victoire {dom['name']}"
            elif meilleur == m["p_nul"]:
                choix = "Match nul"
            else:
                choix = f"Victoire {ext['name']}"
            if meilleur >= 0.68:
                etiq = "🟢 Très sûr"
            elif meilleur >= 0.50:
                etiq = "🟡 Moyen"
            else:
                etiq = "🔴 Risqué"
            items.append((meilleur, (
                f"{etiq} | {heure_match(f)} | {f['league']['name']}\n"
                f"   {dom['name']} vs {ext['name']}\n"
                f"   👉 {choix} ({pct(meilleur)}) | Score probable {m['score']}"
            )))
        except Exception as e:
            log.warning("matinal match: %s", e)
    if not items:
        return None
    items.sort(key=lambda x: x[0], reverse=True)
    return ("☀️ ANALYSE DU JOUR (du moins risqué au plus risqué)\n\n"
            + "\n\n".join(t for _, t in items)
            + "\n\nℹ️ Ce sont des analyses chiffrées, pas des certitudes.")


def trouver_score_reel(a, cache_matchs):
    """Cherche le score réel (dom-ext) d'une analyse via API-Football."""
    dom_id = a["equipes"]["dom"]["id"]
    ext_id = a["equipes"]["ext"]["id"]
    if dom_id not in cache_matchs:
        cache_matchs[dom_id] = api_get("/fixtures", {"team": dom_id, "last": 10}) or []
    liste = sorted(cache_matchs[dom_id], key=lambda m: m["fixture"]["timestamp"])
    for m in liste:
        if m["fixture"]["status"]["short"] not in FINIS:
            continue
        ids = {m["teams"]["home"]["id"], m["teams"]["away"]["id"]}
        if ids != {dom_id, ext_id}:
            continue
        d_match = datetime.fromtimestamp(m["fixture"]["timestamp"], TZ).strftime("%Y-%m-%d")
        if d_match < a["date"]:
            continue
        gh, ga = m["goals"]["home"], m["goals"]["away"]
        if gh is None or ga is None:
            continue
        return f"{gh}-{ga}" if m["teams"]["home"]["id"] == dom_id else f"{ga}-{gh}"
    return None


def pipeline_stat():
    analyses = drive_lister_analyses()
    if not analyses:
        return "📭 Aucune analyse trouvée dans Drive. Fais d'abord quelques /prono."

    # 1) Compléter les scores réels manquants (max 15 équipes interrogées)
    cache_matchs = {}
    aujourdhui = datetime.now(TZ).strftime("%Y-%m-%d")
    for a in analyses:
        if a.get("score_reel") or len(cache_matchs) >= 15:
            continue
        try:
            if a["date"] > aujourdhui:
                continue
            sr = trouver_score_reel(a, cache_matchs)
            if sr:
                a["score_reel"] = sr
                propre = {k: v for k, v in a.items() if not k.startswith("_")}
                drive_sauver_json(a["_nom"], propre)
        except Exception as e:
            log.warning("score réel: %s", e)

    # 2) Calcul des statistiques
    types = {k: [0, 0] for k in
             ["Victoire dom", "Nul", "Victoire ext", "Over 2.5", "BTTS", "Score exact"]}
    reussis = evalues = 0
    somme_lam = somme_buts = reel_dom = somme_pdom = 0.0
    for a in analyses:
        sr = a.get("score_reel")
        if not sr:
            continue
        try:
            gd, ge = [int(x) for x in str(sr).split("-")]
            p = a["probas"]
            choix = max([("Victoire dom", p["dom"]), ("Nul", p["nul"]),
                         ("Victoire ext", p["ext"])], key=lambda x: x[1])[0]
            reel = "Victoire dom" if gd > ge else ("Nul" if gd == ge else "Victoire ext")
            evalues += 1
            types[choix][1] += 1
            if choix == reel:
                types[choix][0] += 1
                reussis += 1
            types["Over 2.5"][1] += 1
            if (p["over25"] >= 0.5) == (gd + ge >= 3):
                types["Over 2.5"][0] += 1
            types["BTTS"][1] += 1
            if (p["btts"] >= 0.5) == (gd >= 1 and ge >= 1):
                types["BTTS"][0] += 1
            types["Score exact"][1] += 1
            if a.get("score_predit") == f"{gd}-{ge}":
                types["Score exact"][0] += 1
            somme_lam += a["lambdas"]["dom"] + a["lambdas"]["ext"]
            somme_buts += gd + ge
            reel_dom += 1 if gd > ge else 0
            somme_pdom += p["dom"]
        except Exception as e:
            log.warning("stat analyse: %s", e)

    total = len(analyses)
    echoues = evalues - reussis
    attente = total - evalues
    taux = (reussis / evalues * 100) if evalues else 0

    def ligne(nom, v):
        return f"• {nom} : {v[0]}/{v[1]} ({v[0] / v[1] * 100:.0f}%)" if v[1] else f"• {nom} : —"

    texte = (
        "📊 BILAN DE TES ANALYSES\n\n"
        f"📁 Total pronos : {total}\n"
        f"⏳ Matchs pas encore joués / introuvables : {attente}\n"
        f"✅ Réussis : {reussis}\n"
        f"❌ Échoués : {echoues}\n"
        f"🎯 Réussite globale (résultat 1N2) : {taux:.0f}%\n\n"
        "📌 Par type :\n" + "\n".join(ligne(k, v) for k, v in types.items())
    )

    # 3) Améliorations proposées par Groq
    if evalues == 0:
        return texte + "\n\n🧠 Pas encore de match terminé à analyser. Reviens après les matchs !"
    prompt = (
        "Voici le bilan de mon modèle d'analyse football (Elo + xG + Poisson Dixon-Coles).\n"
        "Paramètres actuels du code : HOME=1.18, RHO=0.13, K_ELO=30, "
        "DIVISEUR_ELO=1600 (facteur = 10**((elo_dom-elo_ext)/1600)), "
        "xg_against = buts_contre*0.9+0.35, seuils 68% / 50%.\n"
        f"Matchs évalués : {evalues}, réussite 1N2 : {taux:.0f}%.\n"
        + "\n".join(ligne(k, v) for k, v in types.items()) + "\n"
        f"Buts attendus moyens par match : {somme_lam / evalues:.2f} | "
        f"Buts réels moyens : {somme_buts / evalues:.2f}\n"
        f"Victoires domicile réelles : {reel_dom / evalues * 100:.0f}% | "
        f"Proba victoire dom moyenne prédite : {somme_pdom / evalues * 100:.0f}%\n\n"
        "Propose 2 à 3 améliorations CONCRÈTES du code, avec valeur actuelle -> nouvelle valeur "
        "(exemple : « Baisser HOME de 1.18 à 1.12 »). Explique en une phrase simple pourquoi. "
        "Si l'échantillon est trop petit, dis-le franchement."
    )
    conseils = appel_groq(prompt) or "Groq indisponible pour le moment."
    return texte + "\n\n🧠 AMÉLIORATIONS PROPOSÉES :\n" + conseils


# ============================================================
# BOT TELEGRAM
# ============================================================
async def envoyer(update, texte):
    """Envoie un texte en morceaux (limite Telegram 4096 caractères)."""
    for i in range(0, len(texte), 3900):
        try:
            await update.message.reply_text(texte[i:i + 3900])
        except Exception as e:
            log.error("envoi: %s", e)


async def verif(update):
    """Seul le propriétaire (premier /start) peut utiliser le bot."""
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
            await asyncio.to_thread(sauver_chat_id, cid)
        elif CHAT_ID != cid:
            return
        await update.message.reply_text(
            "👋 Bienvenue patron ! Je suis ton bot d'analyse football ⚽\n\n"
            "Voici ce que je sais faire :\n"
            "/prono Equipe vs Equipe → analyse complète\n"
            "/matchs → matchs du jour\n"
            "/stat → bilan de mes analyses + conseils\n"
            "/aide → explication des commandes\n\n"
            "☀️ Chaque matin à 7h (heure Douala), je t'envoie l'analyse du jour."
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
            "/prono Equipe vs Equipe → donne Elo, xG, buts attendus, % de victoire/nul, "
            "score probable, Over 2.5, BTTS + analyse IA. Exemple :\n"
            "/prono Real Madrid vs Arsenal\n\n"
            "/matchs → les matchs d'aujourd'hui (12 max) avec heure et ligue\n\n"
            "/stat → je relis tes anciennes analyses dans Drive, je compare avec les vrais "
            "scores, je te donne ton % de réussite et des idées pour améliorer le modèle\n\n"
            "/aide → ce message"
        )
    except Exception as e:
        log.error("aide: %s", e)


async def cmd_prono(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if not await verif(update):
            return
        texte = " ".join(context.args or [])
        parts = re.split(r"\s+vs\.?\s+", texte.strip(), flags=re.I)
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            await update.message.reply_text(
                "⚠️ Format : /prono Equipe vs Equipe\nExemple : /prono Real Madrid vs Arsenal")
            return
        await update.message.reply_text("⏳ J'analyse le match, patiente un peu...")
        try:
            res = await asyncio.to_thread(pipeline_prono, parts[0].strip(), parts[1].strip())
        except Exception as e:
            log.error("prono: %s", e)
            res = {"texte": "❌ Oups, problème pendant l'analyse. Réessaie dans un instant."}
        await envoyer(update, res["texte"])
    except Exception as e:
        log.error("cmd_prono: %s", e)


async def cmd_matchs(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if not await verif(update):
            return
        try:
            texte = await asyncio.to_thread(texte_matchs)
        except Exception as e:
            log.error("matchs: %s", e)
            texte = "❌ Impossible de récupérer les matchs pour le moment."
        await envoyer(update, texte)
    except Exception as e:
        log.error("cmd_matchs: %s", e)


async def cmd_stat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if not await verif(update):
            return
        await update.message.reply_text("⏳ Je lis tes analyses dans Drive...")
        try:
            texte = await asyncio.to_thread(pipeline_stat)
        except Exception as e:
            log.error("stat: %s", e)
            texte = "❌ Impossible de faire le bilan pour le moment."
        await envoyer(update, texte)
    except Exception as e:
        log.error("cmd_stat: %s", e)


async def envoi_matinal(app):
    """Tâche de 7h00 (Africa/Douala) : envoie l'analyse du jour."""
    try:
        if CHAT_ID is None:
            return
        texte = await asyncio.to_thread(construire_matinal)
        if not texte:
            return  # aucun match : on n'envoie rien
        for i in range(0, len(texte), 3900):
            await app.bot.send_message(chat_id=CHAT_ID, text=texte[i:i + 3900])
    except Exception as e:
        log.error("envoi_matinal: %s", e)


async def erreur_globale(update, context):
    log.error("Erreur non gérée: %s", context.error)


async def post_init(app: Application):
    """Démarre le planificateur et recharge le chat_id."""
    global CHAT_ID
    try:
        CHAT_ID = await asyncio.to_thread(charger_chat_id)
    except Exception as e:
        log.error("post_init chat_id: %s", e)
    try:
        scheduler = AsyncIOScheduler(timezone=TZ_NAME)
        scheduler.add_job(
            envoi_matinal,
            CronTrigger(hour=7, minute=0, timezone=TZ_NAME),
            args=[app], misfire_grace_time=3600,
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
    app.add_handler(CommandHandler("stat", cmd_stat))
    app.add_error_handler(erreur_globale)

    app.run_webhook(
        listen="0.0.0.0",
        port=PORT,
        url_path=BOT_TOKEN,
        webhook_url=f"{RENDER_EXTERNAL_URL}/{BOT_TOKEN}",
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()
