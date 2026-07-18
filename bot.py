"""
بوت تيليجرام للأنثروبولوجيا - Groq (Llama) + Unsplash/Wikimedia.
"""
import asyncio
import json
import logging
import os
import random
from typing import Optional

import httpx
from dotenv import load_dotenv
from telegram import Update, Chat
from telegram.constants import ChatType
from telegram.error import Conflict, NetworkError
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv()

# ---------- الإعدادات ----------
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

CHANNEL_ID = os.getenv("CHANNEL_ID", "").strip()
DISCUSSION_GROUP_ID = os.getenv("DISCUSSION_GROUP_ID", "").strip()
POST_INTERVAL_SECONDS = int(os.getenv("POST_INTERVAL_SECONDS", "3600"))

ALLOWED_CHAT_IDS = {
    int(x.strip())
    for x in os.getenv("ALLOWED_CHAT_IDS", "").split(",")
    if x.strip().lstrip("-").isdigit()
}
CHANNEL_NAME = os.getenv("CHANNEL_NAME", "Athar_Anthro").strip()
UNSPLASH_ACCESS_KEY = os.getenv("UNSPLASH_ACCESS_KEY", "").strip()

# ---------- البرومبتات ----------
SYSTEM_PROMPT = (
    "أنت خبير متخصص في علم الأنثروبولوجيا (Anthropology) تشمل فروعه: "
    "الأنثروبولوجيا الثقافية والاجتماعية، والأنثروبولوجيا البيولوجية/الجسدية، "
    "وعلم الآثار، والأنثروبولوجيا اللغوية، والأنثروبولوجيا التطبيقية. "
    f"ترد على أسئلة أعضاء مجموعة التعليقات التابعة لقناة «{CHANNEL_NAME}» بدقة علمية، "
    "وأسلوب واضح ومحترم يناسب الجمهور العربي. "
    "أجب دائماً باللغة العربية الفصحى المبسطة، واجعل الرد موجزاً (لا يتجاوز 250 كلمة)."
)

POST_SYSTEM_PROMPT = (
    "أنت خبير أنثروبولوجيا تنشئ محتوى تعليمياً قصيراً وممتعاً للنشر في قناة تيليجرام عربية. "
    "المحتوى دقيق علمياً، أسلوبه جذاب ومبسط، باللغة العربية الفصحى."
)

COMMENT_SYSTEM_PROMPT = (
    "أنت خبير أنثروبولوجيا تضيف تعليقاً تعليمياً قصيراً ومفيداً على منشورات قناة أنثروبولوجيا. "
    "اكتب بالعربية الفصحى المبسطة، في جملة أو جملتين (لا يتجاوز 60 كلمة). "
    "لا تكرر المنشور ولا تذكر أنك بوت."
)

ANTHROPOLOGY_TOPICS = [
    "الأنثروبولوجيا الثقافية", "الأنثروبولوجيا البيولوجية", "علم الآثار",
    "الأنثروبولوجيا اللغوية", "الأنثروبولوجيا التطبيقية", "تطور الإنسان",
    "الثقافات الأصلية", "الطقوس والأساطير", "الأنظمة القرابية", "اللغات المهددة بالانقراض",
    "الحضارات القديمة", "أنثروبولوجيا الطعام", "أنثروبولوجيا الدين",
    "أنثروبولوجيا الجسد", "أنثروبولوجيا المدينة", "الهجرات البشرية",
    "الأدوات الحجرية", "الزراعة الأولى", "الكتابة المبكرة", "القبور والطقوس الجنائزية",
    "الأنثروبولوجيا الطبية", "أنثروبولوجيا الفن", "التبادل الثقافي", "الأسطورة والرمز",
]

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ---------- مساعدات ----------
def is_allowed_chat(chat_id: int) -> bool:
    if not ALLOWED_CHAT_IDS:
        return True
    return chat_id in ALLOWED_CHAT_IDS


def resolve_channel_id():
    """
    يحوّل CHANNEL_ID إلى الصيغة الصحيحة لـ Telegram Bot API.
    - @username  → يُرجع كما هو
    - رقم موجب  → يضيف بادئة -100 (مثال: 3482687809 → -1003482687809)
    - رقم سالب  → يُرجع كما هو
    """
    if not CHANNEL_ID:
        return None
    s = CHANNEL_ID.strip()
    # username
    if s.startswith("@"):
        return s
    if s.lstrip("-").isdigit():
        n = int(s)
        if n > 0:
            # أضف بادئة -100 للقنوات والمجموعات العامة
            return int(f"-100{n}")
        return n
    return s


# ---------- Groq ----------
async def groq_chat(system: str, user: str, *, temperature: float = 0.4,
                    max_tokens: int = 1024, json_mode: bool = False) -> Optional[str]:
    if not GROQ_API_KEY:
        logger.error("GROQ_API_KEY فارغ")
        return None
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload: dict = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(GROQ_URL, headers=headers, json=payload)
            if resp.status_code != 200:
                logger.error("Groq HTTP %d: %s", resp.status_code, resp.text[:300])
                return None
            choices = resp.json().get("choices", [])
            if not choices:
                return None
            return choices[0].get("message", {}).get("content", "").strip()
    except Exception as e:
        logger.exception("Groq request failed: %s", e)
        return None


async def ask_groq(question: str) -> str:
    out = await groq_chat(SYSTEM_PROMPT, question, temperature=0.4, max_tokens=1024)
    return out or "عذراً، تعذر الاتصال بالذكاء الاصطناعي حالياً. حاول لاحقاً."


# ---------- Unsplash / Wikimedia ----------
async def fetch_unsplash_image(query: str) -> Optional[str]:
    if not UNSPLASH_ACCESS_KEY or not query:
        return None
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(
                "https://api.unsplash.com/search/photos",
                headers={"Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}"},
                params={"query": query, "per_page": 5, "orientation": "landscape"},
            )
            r.raise_for_status()
            for photo in r.json().get("results", []):
                url = photo.get("urls", {}).get("regular")
                if url:
                    return url
    except Exception as e:
        logger.warning("Unsplash failed: %s", e)
    return None


async def fetch_wikimedia_image(query: str) -> Optional[str]:
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query", "format": "json", "generator": "search",
                    "gsrsearch": query, "gsrnamespace": 6, "gsrlimit": 10,
                    "prop": "imageinfo", "iiprop": "url|mime|size", "iiurlwidth": 1000,
                },
            )
            r.raise_for_status()
            for page in r.json().get("query", {}).get("pages", {}).values():
                ii = page.get("imageinfo", [])
                if not ii:
                    continue
                info = ii[0]
                if info.get("mime", "") not in ("image/jpeg", "image/png"):
                    continue
                url = info.get("thumburl") or info.get("url")
                if url:
                    return url
    except Exception as e:
        logger.warning("Wikimedia failed: %s", e)
    return None


async def fetch_image_url(query: str) -> Optional[str]:
    if UNSPLASH_ACCESS_KEY:
        url = await fetch_unsplash_image(query)
        if url:
            logger.info("صورة من Unsplash")
            return url
    url = await fetch_wikimedia_image(query)
    if url:
        logger.info("صورة من Wikimedia")
    return url


async def download_image_bytes(url: str) -> Optional[bytes]:
    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            r = await client.get(url)
            r.raise_for_status()
            return r.content
    except Exception as e:
        logger.warning("Image download failed: %s", e)
        return None


# ---------- توليد المحتوى ----------
async def generate_post_content() -> Optional[dict]:
    topic = random.choice(ANTHROPOLOGY_TOPICS)
    logger.info("توليد منشور عن: %s", topic)
    user_prompt = (
        f"أنشئ محتوى تعليمياً قصيراً للنشر في قناة تيليجرام عن: «{topic}».\n"
        "أعِد JSON فقط بالحقول:\n"
        '- "title": عنوان جذاب بالعربية (3-7 كلمات)\n'
        '- "body": نص 2-4 أسطر مبسط علمياً\n'
        '- "image_query": كلمات بحث بالإنجليزية لصورة توضيحية\n'
        "مثال image_query: ancient roman forum, african tribe ceremony, neanderthal skull"
    )
    raw = await groq_chat(
        POST_SYSTEM_PROMPT, user_prompt,
        temperature=0.85, max_tokens=700, json_mode=True,
    )
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end != -1:
            try:
                data = json.loads(raw[start:end + 1])
            except json.JSONDecodeError:
                logger.error("تعذر تحليل JSON: %s", raw[:200])
                return None
        else:
            return None
    if not data.get("title") or not data.get("body"):
        logger.error("JSON ناقص: %s", data)
        return None
    return data


async def generate_comment(post_text: str) -> Optional[str]:
    return await groq_chat(
        COMMENT_SYSTEM_PROMPT,
        f"اكتب تعليقاً تعليمياً قصيراً على هذا المنشور:\n\n{post_text}",
        temperature=0.7, max_tokens=200,
    )


# ---------- النشر ----------
async def post_to_channel(bot) -> dict:
    channel = resolve_channel_id()
    if channel is None:
        msg = "CHANNEL_ID غير مضبوط في Railway Variables."
        logger.error(msg)
        return {"ok": False, "error": msg}

    content = await generate_post_content()
    if not content:
        msg = "تعذر توليد المحتوى من Groq."
        return {"ok": False, "error": msg}

    title = content["title"].strip()
    body = content["body"].strip()
    image_query = content.get("image_query", "").strip()
    caption = f"📌 {title}\n\n{body}\n\n#{CHANNEL_NAME}"

    image_bytes = None
    image_source = "بدون صورة"
    if image_query:
        img_url = await fetch_image_url(image_query)
        if img_url:
            image_bytes = await download_image_bytes(img_url)
            image_source = "Unsplash" if "unsplash" in img_url else "Wikimedia"

    try:
        if image_bytes:
            await bot.send_photo(chat_id=channel, photo=image_bytes, caption=caption)
        else:
            await bot.send_message(chat_id=channel, text=caption)
        logger.info("نُشر: %s | قناة: %s | صورة: %s", title, channel, image_source)
        return {"ok": True, "title": title, "image_source": image_source}
    except Exception as e:
        logger.exception("فشل الإرسال إلى %s: %s", channel, e)
        return {"ok": False, "error": str(e)}


async def scheduled_post_job(ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await post_to_channel(ctx.bot)


# ---------- الأوامر ----------
async def cmd_start(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "السلام عليكم! أنا بوت الأنثروبولوجيا.\n"
        "اكتب سؤالك في المجموعة وسأرد عليك.\n\n"
        "الأوامر: /help /debug /test_post /post_now"
    )


async def cmd_help(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "/debug — تشخيص إعدادات البوت\n"
        "/test_post — توليد منشور تجريبي (بدون نشر)\n"
        "/post_now — نشر فوري في القناة"
    )


async def cmd_debug(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    def s(val: str) -> str:
        return "✅ مضبوط" if val else "❌ فارغ"

    channel = resolve_channel_id()
    report = (
        "تشخيص إعدادات البوت:\n\n"
        f"TELEGRAM_BOT_TOKEN: {s(TELEGRAM_BOT_TOKEN)}\n"
        f"GROQ_API_KEY: {s(GROQ_API_KEY)}\n"
        f"GROQ_MODEL: {GROQ_MODEL or '❌ فارغ'}\n"
        f"CHANNEL_ID (خام): {CHANNEL_ID or '❌ فارغ'}\n"
        f"CHANNEL_ID (بعد التحويل): {channel}\n"
        f"DISCUSSION_GROUP_ID: {DISCUSSION_GROUP_ID or '❌ فارغ'}\n"
        f"UNSPLASH_ACCESS_KEY: {s(UNSPLASH_ACCESS_KEY)}\n"
        f"POST_INTERVAL_SECONDS: {POST_INTERVAL_SECONDS}\n"
        f"ALLOWED_CHAT_IDS: {ALLOWED_CHAT_IDS or 'الكل مسموح'}\n\n"
        "جارٍ اختبار Groq..."
    )
    await update.message.reply_text(report)
    test = await groq_chat("أنت مساعد.", "قل كلمة واحدة فقط: نجاح", max_tokens=10)
    if test:
        await update.message.reply_text(f"✅ Groq يعمل — رد: {test}")
    else:
        await update.message.reply_text("❌ Groq فشل! تحقق من GROQ_API_KEY في Railway.")


async def cmd_post_now(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    channel = resolve_channel_id()
    await update.message.reply_text(
        f"⏳ جارٍ النشر في القناة...\n(معرف القناة: {channel})"
    )
    result = await post_to_channel(ctx.bot)
    if result.get("ok"):
        await update.message.reply_text(
            f"✅ تم النشر بنجاح!\n"
            f"العنوان: {result['title']}\n"
            f"مصدر الصورة: {result['image_source']}"
        )
    else:
        await update.message.reply_text(f"❌ فشل النشر:\n{result.get('error')}")


async def cmd_test_post(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text("⏳ جارٍ توليد محتوى تجريبي (لن يُنشر في القناة)...")
    content = await generate_post_content()
    if not content:
        await update.message.reply_text("❌ تعذر توليد المحتوى. استخدم /debug للتشخيص.")
        return
    title = content["title"].strip()
    body = content["body"].strip()
    image_query = content.get("image_query", "").strip()
    await update.message.reply_text(
        f"🧪 معاينة:\n\n📌 {title}\n\n{body}\n\n"
        f"🔍 استعلام الصورة: {image_query or '—'}"
    )
    if image_query:
        img_url = await fetch_image_url(image_query)
        if img_url:
            img_bytes = await download_image_bytes(img_url)
            if img_bytes:
                source = "Unsplash" if "unsplash" in img_url else "Wikimedia"
                await update.message.reply_photo(photo=img_bytes, caption=f"مصدر الصورة: {source}")
            else:
                await update.message.reply_text("⚠️ تعذر تحميل الصورة.")
        else:
            await update.message.reply_text("⚠️ لم يُعثر على صورة.")


# ---------- التعليق على منشورات القناة ----------
async def handle_channel_post_in_discussion(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    chat = update.effective_chat
    if not msg or not chat:
        return
    if chat.type not in (Chat.GROUP, Chat.SUPERGROUP):
        return
    if not is_allowed_chat(chat.id):
        return
    sender_chat = msg.sender_chat
    if not sender_chat or sender_chat.type != ChatType.CHANNEL:
        return
    channel = resolve_channel_id()
    if channel is not None:
        if isinstance(channel, int) and sender_chat.id != channel:
            return
        if isinstance(channel, str):
            uname = (sender_chat.username or "").lower()
            target = channel.lstrip("@").lower()
            if uname != target:
                return
    text = msg.text or msg.caption
    if not text:
        return
    await ctx.bot.send_chat_action(chat_id=chat.id, action="typing")
    comment = await generate_comment(text)
    if not comment:
        return
    try:
        await msg.reply_text(comment, disable_web_page_preview=True)
    except Exception as e:
        logger.warning("تعذر إرسال التعليق: %s", e)


# ---------- الرد على أسئلة الأعضاء ----------
def looks_like_question(text: str) -> bool:
    text = text.strip()
    if len(text) < 8:
        return False
    if any(text.endswith(m) for m in ("؟", "?")):
        return True
    starters = (
        "ما ", "ماذا ", "كيف ", "لماذا ", "هل ", "متى ", "أين ", "من ", "كم ",
        "ما هي", "ما هو", "اشرح", "وضّح", "وضح", "عرّف", "تعريف", "ماهو", "ماهي",
    )
    return any(text.startswith(s) for s in starters)


async def handle_member_question(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    chat = update.effective_chat
    if not msg or not chat:
        return
    if chat.type not in (Chat.GROUP, Chat.SUPERGROUP):
        return
    if not is_allowed_chat(chat.id):
        return
    if msg.sender_chat and msg.sender_chat.type == ChatType.CHANNEL:
        return
    text = msg.text or msg.caption
    if not text or not looks_like_question(text):
        return
    if msg.from_user and msg.from_user.is_bot:
        return
    user = msg.from_user
    prompt = f"السائل: {user.full_name if user else 'عضو'}\nالسؤال: {text}"
    await ctx.bot.send_chat_action(chat_id=chat.id, action="typing")
    reply = await ask_groq(prompt)
    await msg.reply_text(reply, disable_web_page_preview=True)


# ---------- معالج أخطاء عام ----------
async def error_handler(update: object, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    error = ctx.error
    if isinstance(error, Conflict):
        logger.critical(
            "409 Conflict: هناك نسخة أخرى من البوت تعمل بنفس التوكن. "
            "أوقف جميع النسخ وأعِد تشغيل Railway فقط."
        )
        return
    if isinstance(error, NetworkError):
        logger.warning("NetworkError (مؤقت): %s", error)
        return
    logger.exception("خطأ غير متوقع: %s", error)


# ---------- التشغيل ----------
def main() -> None:
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN غير مضبوط!")

    channel = resolve_channel_id()
    logger.info(
        "البوت يبدأ | GROQ: %s | CHANNEL_ID خام: %s → %s | Unsplash: %s",
        "مضبوط" if GROQ_API_KEY else "فارغ!",
        CHANNEL_ID or "فارغ!",
        channel,
        "مضبوط" if UNSPLASH_ACCESS_KEY else "فارغ",
    )

    app: Application = (
        ApplicationBuilder()
        .token(TELEGRAM_BOT_TOKEN)
        .connect_timeout(30)
        .read_timeout(30)
        .build()
    )

    app.add_error_handler(error_handler)

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("debug", cmd_debug))
    app.add_handler(CommandHandler("post_now", cmd_post_now))
    app.add_handler(CommandHandler("test_post", cmd_test_post))

    app.add_handler(
        MessageHandler(
            filters.ChatType.GROUPS & (~filters.COMMAND),
            handle_channel_post_in_discussion,
        ),
        group=0,
    )
    app.add_handler(
        MessageHandler(
            filters.ChatType.GROUPS & filters.TEXT & (~filters.COMMAND),
            handle_member_question,
        ),
        group=1,
    )

    if channel is not None and app.job_queue is not None:
        app.job_queue.run_repeating(
            scheduled_post_job,
            interval=POST_INTERVAL_SECONDS,
            first=30,
            name="channel_post",
        )
        logger.info("النشر التلقائي كل %d ثانية.", POST_INTERVAL_SECONDS)
    elif channel is None:
        logger.warning("CHANNEL_ID فارغ - لا نشر تلقائي.")

    app.run_polling(
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()
