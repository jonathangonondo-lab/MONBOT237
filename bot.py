import os
import logging
import requests
import asyncio
import threading
from datetime import datetime, date
from zoneinfo import ZoneInfo
from http.server import BaseHTTPRequestHandler, HTTPServer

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

TZ = ZoneInfo("Africa/Douala")

chat_ids = set()

groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

HEADERS_FOOTBALL = {
    "x-rapidapi-key": API_FOOTBALL_KEY,
    "x-rapidapi-host": "v3.football.api-sports.io"
}

# ---------- API FOOTBALL ----------
def get_fixtures_today():
    today = date.today().isoformat()
    url = "https://v3.football.api-sports.io/fixtures"
    try:
        r = requests.get(url, headers=HEADERS_FOOTBALL, params={"date": today}, timeout=20)
        data = r.json()
        return data.get("response", [])
    except Exception as e:
        logger.error(f"Football API error: {e}")
        return []

def format_match(f):
    try:
        league = f["league"]["name"]
        home = f["teams"]["home"]["name"]
        away = f["teams"]["away"]["name"]
        hour = f["fixture"]["date"][11:16]
        return f"{hour} - {home} vs {away} ({league})"
    except Exception:
        return ""

# ---------- TAVILY ----------
def tavily_search(query):
    if not TAVILY_API_KEY:
        return ""
    try:
        r = requests.post(
            "https://api.tavily.com/search",
            json={"api_key": TAVILY_API_KEY, "query": query, "max_results": 3},
            timeout=20
        )
        data = r.json()
        texts = []
        for res in data.get("results", []):
            texts.append(res.get("content", "")[:500])
        return "\n".join(texts)
    except Exception as e:
        logger.error(f"Tavily error: {e}")
        return ""

# ---------- GROQ ----------
def ask_groq(prompt):
    if not groq_client:
        return "AI unavailable (GROQ_API_KEY missing)."
    try:
        chat = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=800
        )
        return chat.choices[0].message.content
    except Exception as e:
        logger.error(f"Groq error: {e}")
        return f"AI error: {e}"

def analyse_match(home, away):
    infos = tavily_search(f"{home} vs {away} form injuries prediction")
    prompt = f"""
You are a football betting expert. Analyse: {home} vs {away}.
Recent info: {infos}
Answer in French, short and clear:
1. Form of both teams
2. 1X2 prediction + probable score
3. 1 safe bet with confidence in %
4. 1 risky bet
Do not invent injuries if no info.
"""
    return ask_groq(prompt)

# ---------- COMMANDS ----------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    chat_ids.add(chat_id)
    msg = (
        "Bienvenue sur le Bot Prono Football !\n\n"
        "Commandes :\n"
        "/matchs - Matchs du jour\n"
        "/prono [equipe] - Ex: /prono Real Madrid\n"
        "/aide - Aide\n\n"
        "Chaque jour a 7h00, tu recois les 3 meilleurs pronos."
    )
    await update.message.reply_text(msg)

async def aide(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = (
        "AIDE\n\n"
        "/start - Demarrer\n"
        "/matchs - Voir les matchs du jour\n"
        "/prono [equipe] - Analyser un match\n"
        "Exemple : /prono PSG\n\n"
        "Envoi auto chaque jour a 7h00."
    )
    await update.message.reply_text(msg)

async def matchs(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Je recupere les matchs du jour...")
    fixtures = get_fixtures_today()
    if not fixtures:
        await update.message.reply_text("Aucun match trouve aujourd'hui ou erreur API.")
        return
    lines = []
    for f in fixtures[:20]:
        txt = format_match(f)
        if txt:
            lines.append(txt)
    await update.message.reply_text("MATCHS DU JOUR\n\n" + "\n".join(lines))

async def prono(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Utilise : /prono [equipe]\nExemple : /prono Real Madrid")
        return
    equipe = " ".join(context.args)
    await update.message.reply_text(f"Analyse de {equipe} en cours...")
    fixtures = get_fixtures_today()
    target = None
    for f in fixtures:
        home = f["teams"]["home"]["name"]
        away = f["teams"]["away"]["name"]
        if equipe.lower() in home.lower() or equipe.lower() in away.lower():
            target = f
            break
    if not target:
        analyse = analyse_match(equipe, "opponent today")
        await update.message.reply_text(f"ANALYSE - {equipe}\n\n{analyse}")
        return
    home = target["teams"]["home"]["name"]
    away = target["teams"]["away"]["name"]
    analyse = analyse_match(home, away)
    await update.message.reply_text(f"ANALYSE - {home} vs {away}\n\n{analyse}")

# ---------- AUTO SEND 7H00 ----------
async def loop_7h(app):
    already_sent = ""
    while True:
        try:
            now = datetime.now(TZ)
            today_str = now.strftime("%Y-%m-%d")
            if now.hour == 7 and now.minute == 0 and already_sent != today_str:
                already_sent = today_str
                if chat_ids:
                    fixtures = get_fixtures_today()
                    top = fixtures[:3]
                    for chat_id in list(chat_ids):
                        try:
                            await app.bot.send_message(chat_id, "TOP 3 PRONOS DU JOUR - 7h00")
                            for f in top:
                                home = f["teams"]["home"]["name"]
                                away = f["teams"]["away"]["name"]
                                analyse = analyse_match(home, away)
                                await app.bot.send_message(chat_id, f"{home} vs {away}\n\n{analyse}")
                        except Exception as e:
                            logger.error(f"Send 7h error: {e}")
            await asyncio.sleep(60)
        except Exception as e:
            logger.error(f"Loop 7h error: {e}")
            await asyncio.sleep(60)

# ---------- FAKE WEB SERVER FOR RENDER FREE ----------
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"Bot is running")
    def log_message(self, format, *args):
        return

def start_web_server():
    port = int(os.getenv("PORT", 10000))
    server = HTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    logger.info(f"Web server started on port {port}")

# ---------- MAIN ----------
async def post_init(app):
    asyncio.create_task(loop_7h(app))

def main():
    if not BOT_TOKEN:
        logger.error("BOT_TOKEN missing!")
        return
    start_web_server()
    app = Application.builder().token(BOT_TOKEN).post_init(post_init).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("aide", aide))
    app.add_handler(CommandHandler("matchs", matchs))
    app.add_handler(CommandHandler("prono", prono))
    logger.info("Bot starting in polling...")
    app.run_polling(drop_pending_updates=True)

if __name__ == "__main__":
    main()
