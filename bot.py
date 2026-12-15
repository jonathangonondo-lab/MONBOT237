import os
import json
import logging
import requests
import asyncio
from datetime import datetime, date, time as dtime
from zoneinfo import ZoneInfo

from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes
from groq import Groq

# ---------- CONFIG ----------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BOT_TOKEN = os.getenv("BOT_TOKEN", "")
API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
PORT = int(os.getenv("PORT", "10000"))
RENDER_URL = os.getenv("RENDER_EXTERNAL_URL", "")
TZ = ZoneInfo("Africa/Douala")

# En memoire seulement, rien n'est sauvegarde
chat_ids = set()

groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

HEADERS_FOOTBALL = {
    "x-rapidapi-key": API_FOOTBALL_KEY,
    "x-rapidapi-host": "v3.football.api-sports.io"
}

# ---------- API-FOOTBALL ----------
def get_fixtures_today():
    today = date.today().isoformat()
    url = "https://v3.football.api-sports.io/fixtures"
    params = {"date": today}
    try:
        r = requests.get(url, headers=HEADERS_FOOTBALL, params=params, timeout=20)
        data = r.json()
        return data.get("response", [])
    except Exception as e:
        logger.error(f"Erreur API-Football: {e}")
        return []

def format_match(f):
    try:
        league = f["league"]["name"]
        home = f["teams"]["home"]["name"]
        away = f["teams"]["away"]["name"]
        hour = f["fixture"]["date"][11:16]
        return f"⚽ {hour} - {home} vs {away} ({league})"
    except Exception:
        return ""

# ---------- TAVILY ----------
def tavily_search(query):
    if not TAVILY_API_KEY:
        return ""
    try:
        r = requests.post(
            "https://api.tavily.com/search",
            json={"api_key": TAVILY_API_KEY, "query": query, "max_results": 3, "search_depth": "basic"},
            timeout=20
        )
        data = r.json()
        texts = []
        for res in data.get("results", []):
            texts.append(res.get("content", "")[:500])
        return "\n".join(texts)
    except Exception as e:
        logger.error(f"Erreur Tavily: {e}")
        return ""

# ---------- GROQ ----------
def ask_groq(prompt):
    if not groq_client:
        return "IA indisponible (pas de GROQ_API_KEY)."
    try:
        chat = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=800
        )
        return chat.choices[0].message.content
    except Exception as e:
        logger.error(f"Erreur Groq: {e}")
        return f"Erreur IA: {e}"

def analyse_match(home, away):
    infos = tavily_search(f"{home} vs {away} blessés absents forme pronostic")
    prompt = f"""
Tu es un expert en paris football. Analyse ce match : {home} vs {away}.
Infos récentes : {infos}
Donne une réponse courte et claire en français avec :
1. Forme des 2 équipes
2. Ton prono 1X2 + score probable
3. 1 pari safe (Over/Under ou BTTS) avec confiance en %
4. 1 pari risqué
Reste simple, sans inventer de blessés si tu n'as pas d'info.
"""
    return ask_groq(prompt)

# ---------- COMMANDES ----------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    chat_ids.add(chat_id)
    msg = (
        "👋 Bienvenue sur le Bot Prono Football !\n\n"
        "Commandes :\n"
        "/matchs - Matchs du jour\n"
        "/prono [équipe] - Ex: /prono Real Madrid\n"
        "/aide - Aide\n\n"
        "Chaque jour à 7h00, tu reçois automatiquement les 3 meilleurs pronos du jour."
    )
    await update.message.reply_text(msg)

async def aide(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = (
        "📖 AIDE\n\n"
        "/start - Démarrer le bot\n"
        "/matchs - Voir les matchs du jour\n"
        "/prono [équipe] - Analyser un match\n"
        "Exemple : /prono PSG\n\n"
        "Le bot envoie les 3 meilleurs pronos chaque jour à 7h00."
    )
    await update.message.reply_text(msg)

async def matchs(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("🔍 Je récupère les matchs du jour...")
    fixtures = get_fixtures_today()
    if not fixtures:
        await update.message.reply_text("Aucun match trouvé aujourd'hui ou erreur API.")
        return
    lines = []
    for f in fixtures[:20]:
        txt = format_match(f)
        if txt:
            lines.append(txt)
    msg = "⚽ MATCHS DU JOUR\n\n" + "\n".join(lines)
    await update.message.reply_text(msg)

async def prono(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Utilise : /prono [équipe]\nExemple : /prono Real Madrid")
        return
    equipe = " ".join(context.args)
    await update.message.reply_text(f"🔍 Analyse de {equipe} en cours...")
    fixtures = get_fixtures_today()
    target = None
    for f in fixtures:
        home = f["teams"]["home"]["name"]
        away = f["teams"]["away"]["name"]
        if equipe.lower() in home.lower() or equipe.lower() in away.lower():
            target = f
            break
    if not target:
        # Si pas de match aujourd'hui, on fait une analyse generale
        analyse = analyse_match(equipe, "adversaire du jour")
        await update.message.reply_text(f"📊 ANALYSE - {equipe}\n\n{analyse}")
        return
    home = target["teams"]["home"]["name"]
    away = target["teams"]["away"]["name"]
    analyse = analyse_match(home, away)
    await update.message.reply_text(f"📊 ANALYSE - {home} vs {away}\n\n{analyse}")

# ---------- ENVOI 7H00 ----------
async def envoi_7h(context: ContextTypes.DEFAULT_TYPE):
    if not chat_ids:
        logger.info("Aucun chat_id pour l'envoi 7h00")
        return
    fixtures = get_fixtures_today()
    if not fixtures:
        return
    # On prend les 3 premiers matchs avec le plus de stats simples
    top = fixtures[:3]
    for chat_id in list(chat_ids):
        try:
            await context.bot.send_message(chat_id, "☀️ TOP 3 PRONOS DU JOUR - 7h00")
            for f in top:
                home = f["teams"]["home"]["name"]
                away = f["teams"]["away"]["name"]
                analyse = analyse_match(home, away)
                await context.bot.send_message(chat_id, f"📊 {home} vs {away}\n\n{analyse}")
        except Exception as e:
            logger.error(f"Erreur envoi 7h00 a {chat_id}: {e}")

# ---------- MAIN ----------
def main():
    if not BOT_TOKEN:
        logger.error("BOT_TOKEN manquant !")
        return
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("aide", aide))
    app.add_handler(CommandHandler("matchs", matchs))
    app.add_handler(CommandHandler("prono", prono))

    # Job quotidien 7h00 heure de Douala
    app.job_queue.run_daily(envoi_7h, time=dtime(hour=7, minute=0, tzinfo=TZ))

    if RENDER_URL:
        # Mode Webhook pour Render
        webhook_url = f"{RENDER_URL}/{BOT_TOKEN}"
        logger.info(f"Mode Webhook : {webhook_url}")
        app.run_webhook(
            listen="0.0.0.0",
            port=PORT,
            url_path=BOT_TOKEN,
            webhook_url=webhook_url,
            drop_pending_updates=True
        )
    else:
        logger.info("Mode Polling local")
        app.run_polling(drop_pending_updates=True)

if __name__ == "__main__":
    main()
