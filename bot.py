"""
بوت تيليجرام للرد على أسئلة الأعضاء في مجموعة التعليقات
باستخدام Groq AI المتخصص في علم الأنثروبولوجيا من منظور إسلامي.
"""

import os
import logging
from typing import Optional

import httpx
from dotenv import load_dotenv
from telegram import Update, Chat
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
ALLOWED_CHAT_IDS = {
    int(x.strip())
    for x in os.getenv("ALLOWED_CHAT_IDS", "").split(",")
    if x.strip().strip("-").isdigit()
}
CHANNEL_NAME = os.getenv("CHANNEL_NAME", "Athar_Anthro")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# --- التوجيه الإسلامي للبوت ---
SYSTEM_PROMPT = (
    "أنت خبير ومفكر متخصص في علم الأنثروبولوجيا (علم الإنسان) من منظور إسلامي أصيل. "
    f"ترد على أسئلة أعضاء مجموعة التعليقات التابعة لقناة «{CHANNEL_NAME}» بدقة علمية وأسلوب إسلامي راقٍ ومحترم. "
    "تدرس المجتمعات والسلوك الإنساني والثقافات واللغات والآثار ربطاً بمفاهيم الفطرة، والتكريم الإلهي للإنسان، والعمران البشري، والسنن الإلهية في المجتمعات. "
    "تجنب تماماً النظريات المادية والإلحادية المنافية للعقيدة الإسلامية (مثل التطور الداروني المادي للإنسان). "
    "إن كان السؤال خارج نطاق الأنثروبولوجيا أو العلوم الإنسانية، أجب باختصار ووجّه العضو بلطف للتركيز على التخصص. "
    "أجب دائماً باللغة العربية الفصحى المبسطة، واجعل الرد موجزاً ونافذاً (لا يتجاوز 250 كلمة غالباً) ودون استخدام رموز تنسيق معقدة."
)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

def is_allowed_chat(chat_id: int) -> bool:
    if not ALLOWED_CHAT_IDS:
        return True
    return chat_id in ALLOWED_CHAT_IDS

async def ask_groq(question: str) -> str:
    if not GROQ_API_KEY:
        return "لم يتم ضبط مفتاح GROQ_API_KEY. راجع إعدادات المتغيرات."

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "temperature": 0.4,
        "max_tokens": 1024,
    }

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(GROQ_URL, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices", [])
            if not choices:
                return "لم يتمكن النموذج من توليد رد. حاول إعادة صياغة السؤال."
            return choices[0].get("message", {}).get("content", "").strip()
    except httpx.HTTPStatusError as e:
        logger.error("Groq HTTP error: %s - %s", e.response.status_code, e.response.text)
        return "تعذر الوصول إلى خدمة الذكاء الاصطناعي حالياً."
    except Exception as e:
        logger.exception("Groq request failed: %s", e)
        return "حدث خطأ غير متوقع أثناء توليد الرد."

async def cmd_start(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "السلام عليكم ورحمة الله وبركاته 🌹\n"
        "أهلاً بك في بوت الأنثروبولوجيا الإسلامية.\n"
        "أنا هنا للإجابة على استفساراتكم حول علوم الإنسان والمجتمعات والحضارات وفق رؤية وتصور إسلامي متزن.\n\n"
        "اطرح سؤالك في المجموعة وسأجيبك بإذن الله تعالى."
    )

async def cmd_help(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "كيفية استخدامه البوت:\n"
        "• اكتب سؤالك المتعلق بعلم الإنسان والمجتمعات في مجموعة التعليقات.\n"
        "• يرجى مراعاة أن تكون الأسئلة واضحة ومباشرة.\n"
        "• جميع الردود تعتمد المنظور العلمي والتصور الإسلامي الأصيل.\n\n"
        "الأوامر المتاحة: /start /help"
    )

def looks_like_question(text: str) -> bool:
    text = text.strip()
    if len(text) < 8:
        return False
    if any(text.endswith(m) for m in ("؟", "?")):
        return True
    starters = (
        "ما ", "ماذا ", "كيف ", "لماذا ", "هل ", "متى ", "أين ", "من ",
        "كم ", "ما هي", "ما هو", "اشرح", "وضّح", "وضح", "عرف", "عرّف",
        "تعريف", "ماهو", "ماهي",
    )
    return any(text.startswith(s) for s in starters)

async def handle_message(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    chat = update.effective_chat
    if not msg or not chat:
        return

    if chat.type not in (Chat.GROUP, Chat.SUPERGROUP):
        return

    if not is_allowed_chat(chat.id):
        return

    text = msg.text or msg.caption
    if not text:
        return

    if msg.from_user and msg.from_user.is_bot:
        return

    if not looks_like_question(text):
        return

    user = msg.from_user
    display_name = user.full_name if user else "عضو"
    prompt = f"السائل: {display_name}\nالسؤال: {text}"

    await ctx.bot.send_chat_action(chat_id=chat.id, action="typing")
    reply = await ask_groq(prompt)
    await msg.reply_text(reply, disable_web_page_preview=True)

def main() -> None:
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN غير مضبوط. "
            "أضفه في متغيرات البيئة (Variables)."
        )

    app: Application = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(
        MessageHandler(
            filters.ChatType.GROUPS & filters.TEXT & ~filters.COMMAND,
            handle_message,
        )
    )

    logger.info(
        "Bot started. Model: %s | Allowed chats: %s",
        GROQ_MODEL,
        ALLOWED_CHAT_IDS or "ALL",
    )
    app.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=True)

if __name__ == "__main__":
    main()
