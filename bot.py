import os
import logging
import asyncio
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

import requests
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes
from groq import Groq

# ---------- CONFIG ----------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BOT_TOKEN = os.getenv("BOT_TOKEN", "")
API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
# Optionnel : ton chat_id Telegram, pour recevoir l'envoi de 7h meme apres un redemarrage
ADMIN_CHAT_ID = os.getenv("ADMIN_CHAT_ID", "").strip()

# Fuseau horaire (Douala = UTC+1, sans heure d'ete). Fallback si tzdata absent.
TZ_NAME = "Africa/Douala"
try:
    from zoneinfo import ZoneInfo
    TZ = ZoneInfo(TZ_NAME)
except Exception:
    TZ = timezone(timedelta(hours=1))

chat_ids = set()
if ADMIN_CHAT_ID.lstrip("-").isdigit():
    chat_ids.add(int(ADMIN_CHAT_ID))

groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

HEADERS_FOOTBALL = {
    "x-apisports-key": API_FOOTBALL_KEY,
}

# ---------- GRANDS CHAMPIONNATS (IDs API-Football) ----------
# id: (nom affiche, priorite d'affichage : plus petit = plus haut)
BIG_LEAGUES = {
    2:   ("Ligue des champions", 1),
    3:   ("Ligue Europa", 2),
    848: ("Ligue Europa Conference", 3),
    39:  ("Premier League", 4),
    140: ("La Liga", 5),
    135: ("Serie A", 6),
    78:  ("Bundesliga", 7),
    61:  ("Ligue 1", 8),
    94:  ("Primeira Liga", 9),
    88:  ("Eredivisie", 10),
    1:   ("Coupe du monde", 11),
    4:   ("Euro", 12),
    6:   ("CAN", 13),
    9:   ("Copa America", 14),
    5:   ("Ligue des nations UEFA", 15),
}

LIVE_STATUS = {"1H", "HT", "2H", "ET", "BT", "P", "LIVE", "INT"}
DONE_STATUS = {"FT", "AET", "PEN"}

# ---------- OUTILS ----------
def split_message(text, limit=3900):
    """Decoupe un long texte en morceaux acceptes par Telegram (max 4096)."""
    parts, current = [], ""
    for line in text.split("\n"):
        if len(current) + len(line) + 1 > limit:
            parts.append(current)
            current = ""
        current += line + "\n"
    if current.strip():
        parts.append(current)
    return parts

async def reply_long(update: Update, text):
    for part in split_message(text):
        await update.message.reply_text(part)

# ---------- API FOOTBALL (avec cache pour economiser le quota) ----------
_cache = {"day": None, "ts": 0.0, "data": []}
CACHE_SECONDS = 600  # 10 minutes

def get_fixtures_today():
    today = datetime.now(TZ).date().isoformat()
    now = time.time()
    if _cache["day"] == today and now - _cache["ts"] < CACHE_SECONDS and _cache["data"]:
        return _cache["data"]
    if not API_FOOTBALL_KEY:
        logger.error("API_FOOTBALL_KEY manquante")
        return []
    try:
        r = requests.get(
            "https://v3.football.api-sports.io/fixtures",
            headers=HEADERS_FOOTBALL,
            params={"date": today, "timezone": TZ_NAME},
            timeout=20,
        )
        r.raise_for_status()
        data = r.json()
        if data.get("errors"):
            logger.error(f"Football API errors: {data['errors']}")
        result = data.get("response", [])
        if result:
            _cache.update({"day": today, "ts": now, "data": result})
        return result
    except Exception as e:
        logger.error(f"Football API error: {e}")
        return _cache["data"] if _cache["day"] == today else []

def filter_big_leagues(fixtures):
    big = [f for f in fixtures if f.get("league", {}).get("id") in BIG_LEAGUES]
    big.sort(key=lambda f: (BIG_LEAGUES[f["league"]["id"]][1], f["fixture"]["date"]))
    return big

def local_hour(f):
    try:
        dt = datetime.fromisoformat(f["fixture"]["date"])
        return dt.astimezone(TZ).strftime("%H:%M")
    except Exception:
        return "--:--"

def format_match(f):
    try:
        home = f["teams"]["home"]["name"]
        away = f["teams"]["away"]["name"]
        status = f["fixture"]["status"]["short"]
        gh, ga = f["goals"]["home"], f["goals"]["away"]
        if status in LIVE_STATUS:
            return f"EN DIRECT {gh}-{ga} - {home} vs {away}"
        if status in DONE_STATUS:
            return f"Termine {gh}-{ga} - {home} vs {away}"
        return f"{local_hour(f)} - {home} vs {away}"
    except Exception:
        return ""

def build_matchs_text(fixtures, title):
    """Regroupe les matchs par championnat."""
    lines, last_league = [title, ""], None
    for f in fixtures:
        txt = format_match(f)
        if not txt:
            continue
        league = f["league"]["name"]
        if league != last_league:
            if last_league is not None:
                lines.append("")
            lines.append(f"== {league} ==")
            last_league = league
        lines.append(txt)
    return "\n".join(lines)

# ---------- TAVILY ----------
def tavily_search(query):
    if not TAVILY_API_KEY:
        return ""
    try:
        r = requests.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {TAVILY_API_KEY}"},
            json={"query": query, "max_results": 3},
            timeout=20,
        )
        r.raise_for_status()
        data = r.json()
        return "\n".join(res.get("content", "")[:500] for res in data.get("results", []))
    except Exception as e:
        logger.error(f"Tavily error: {e}")
        return ""

# ---------- GROQ ----------
def ask_groq(prompt):
    if not groq_client:
        return "IA indisponible (GROQ_API_KEY manquante)."
    try:
        chat = groq_client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=1500,  # marge pour le raisonnement du modele
        )
        return chat.choices[0].message.content or "Reponse vide de l'IA."
    except Exception as e:
        logger.error(f"Groq error: {e}")
        return "Erreur IA, reessaie dans un instant."

def analyse_match(home, away=None):
    if away:
        sujet = f"{home} vs {away}"
        infos = tavily_search(f"{home} vs {away} form injuries prediction")
    else:
        sujet = f"le prochain match de {home}"
        infos = tavily_search(f"{home} next match form injuries prediction")
    prompt = f"""
You are a football betting expert. Analyse: {sujet}.
Recent info: {infos}
Answer in French, short and clear:
1. Form of both teams
2. 1X2 prediction + probable score
3. 1 safe bet with confidence in %
4. 1 risky bet
Do not invent injuries or facts if no info. If you don't know the match, say so.
"""
    return ask_groq(prompt)

# ---------- COMMANDES ----------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_ids.add(update.effective_chat.id)
    msg = (
        "Bienvenue sur le Bot Prono Football !\n\n"
        "Commandes :\n"
        "/matchs - Matchs du jour des grands championnats\n"
        "/matchs tous - Tous les matchs du jour\n"
        "/prono [equipe] - Ex: /prono Real Madrid\n"
        "/aide - Aide\n\n"
        "Chaque jour a 7h00, tu recois les 3 meilleurs pronos.\n"
        "Rappel : les pronostics sont indicatifs, joue de facon responsable."
    )
    await update.message.reply_text(msg)

async def aide(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = (
        "AIDE\n\n"
        "/start - Demarrer et activer l'envoi de 7h00\n"
        "/matchs - Grands championnats du jour\n"
        "/matchs tous - Tous les matchs du jour\n"
        "/prono [equipe] - Analyser un match\n"
        "Exemple : /prono PSG\n\n"
        "Championnats suivis : Ligue des champions, Europa, Premier League, "
        "La Liga, Serie A, Bundesliga, Ligue 1, Primeira Liga, Eredivisie, "
        "competitions de selections."
    )
    await update.message.reply_text(msg)

async def matchs(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_ids.add(update.effective_chat.id)
    await update.message.reply_text("Je recupere les matchs du jour...")
    fixtures = await asyncio.to_thread(get_fixtures_today)
    if not fixtures:
        await update.message.reply_text("Aucun match trouve aujourd'hui ou erreur API.")
        return

    show_all = bool(context.args) and context.args[0].lower() in ("tous", "all")
    if show_all:
        fixtures = sorted(
            fixtures,
            key=lambda f: (BIG_LEAGUES.get(f["league"]["id"], ("", 99))[1], f["league"]["name"], f["fixture"]["date"]),
        )
        title = f"TOUS LES MATCHS DU JOUR ({len(fixtures)})"
    else:
        fixtures = filter_big_leagues(fixtures)
        title = "MATCHS DU JOUR - GRANDS CHAMPIONNATS"
        if not fixtures:
            await update.message.reply_text(
                "Aucun match de grand championnat aujourd'hui.\n"
                "Tape /matchs tous pour voir tous les matchs."
            )
            return
    await reply_long(update, build_matchs_text(fixtures, title))

async def prono(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Utilise : /prono [equipe]\nExemple : /prono Real Madrid")
        return
    equipe = " ".join(context.args).strip()
    await update.message.reply_text(f"Analyse de {equipe} en cours...")
    fixtures = await asyncio.to_thread(get_fixtures_today)
    target = None
    for f in fixtures:
        home = f["teams"]["home"]["name"]
        away = f["teams"]["away"]["name"]
        if equipe.lower() in home.lower() or equipe.lower() in away.lower():
            target = f
            break
    if not target:
        analyse = await asyncio.to_thread(analyse_match, equipe)
        await reply_long(update, f"ANALYSE - {equipe}\n(pas de match trouve aujourd'hui)\n\n{analyse}")
        return
    home = target["teams"]["home"]["name"]
    away = target["teams"]["away"]["name"]
    analyse = await asyncio.to_thread(analyse_match, home, away)
    await reply_long(update, f"ANALYSE - {home} vs {away}\n\n{analyse}")

async def error_handler(update, context: ContextTypes.DEFAULT_TYPE):
    logger.error("Erreur non geree", exc_info=context.error)

# ---------- ENVOI AUTO 7H00 ----------
async def loop_7h(app):
    already_sent = ""
    while True:
        try:
            now = datetime.now(TZ)
            today_str = now.strftime("%Y-%m-%d")
            # Fenetre de 10 minutes pour ne pas rater l'envoi
            if now.hour == 7 and now.minute < 10 and already_sent != today_str:
                already_sent = today_str
                if chat_ids:
                    fixtures = await asyncio.to_thread(get_fixtures_today)
                    top = filter_big_leagues(fixtures)
                    top = [f for f in top if f["fixture"]["status"]["short"] not in DONE_STATUS][:3]
                    if not top:
                        top = fixtures[:3]
                    analyses = []
                    for f in top:
                        home = f["teams"]["home"]["name"]
                        away = f["teams"]["away"]["name"]
                        analyse = await asyncio.to_thread(analyse_match, home, away)
                        analyses.append(f"{home} vs {away}\n\n{analyse}")
                    for chat_id in list(chat_ids):
                        try:
                            if not analyses:
                                await app.bot.send_message(chat_id, "Aucun match a analyser aujourd'hui.")
                                continue
                            await app.bot.send_message(chat_id, "TOP 3 PRONOS DU JOUR - 7h00")
                            for text in analyses:
                                for part in split_message(text):
                                    await app.bot.send_message(chat_id, part)
                        except Exception as e:
                            logger.error(f"Send 7h error ({chat_id}): {e}")
            await asyncio.sleep(30)
        except Exception as e:
            logger.error(f"Loop 7h error: {e}")
            await asyncio.sleep(30)

# ---------- FAUX SERVEUR WEB POUR RENDER ----------
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"Bot is running")

    def do_HEAD(self):  # pour les pings UptimeRobot
        self.send_response(200)
        self.end_headers()

    def log_message(self, format, *args):
        return

def start_web_server():
    port = int(os.getenv("PORT", 10000))
    server = HTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    logger.info(f"Web server started on port {port}")

# ---------- MAIN ----------
async def post_init(app):
    app.bot_data["loop_7h_task"] = asyncio.create_task(loop_7h(app))

def main():
    if not BOT_TOKEN:
        logger.error("BOT_TOKEN missing!")
        return
    if not API_FOOTBALL_KEY:
        logger.warning("API_FOOTBALL_KEY missing: /matchs ne fonctionnera pas")
    start_web_server()
    app = Application.builder().token(BOT_TOKEN).post_init(post_init).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("aide", aide))
    app.add_handler(CommandHandler("matchs", matchs))
    app.add_handler(CommandHandler("prono", prono))
    app.add_error_handler(error_handler)
    logger.info("Bot starting in polling...")
    app.run_polling(drop_pending_updates=True)

if __name__ == "__main__":
    main()
