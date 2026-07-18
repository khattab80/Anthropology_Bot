"""
بوت تيليجرام للأنثروبولوجيا يعمل بالذكاء الاصطناعي (Groq - Llama).

الميزات:
1. الرد على أسئلة الأعضاء في مجموعة التعليقات.
2. نشر منشور قصير مع صورة توضيحية في القناة كل ساعة.
3. التعليق تلقائياً على منشورات القناة داخل مجموعة التعليقات.

مصادر الصور: Unsplash (إن وُجد مفتاح) ثم Wikimedia Commons كاحتياط.
"""
import json
import logging
import os
import random
from typing import Optional

import httpx
from dotenv import load_dotenv
from telegram import Update, Chat
from telegram.constants import ChatType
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
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

CHANNEL_ID = os.getenv("CHANNEL_ID", "")
DISCUSSION_GROUP_ID = os.getenv("DISCUSSION_GROUP_ID", "")
POST_INTERVAL_SECONDS = int(os.getenv("POST_INTERVAL_SECONDS", "3600"))

ALLOWED_CHAT_IDS = {
    int(x.strip())
    for x in os.getenv("ALLOWED_CHAT_IDS", "").split(",")
    if x.strip().strip("-").isdigit()
}
CHANNEL_NAME = os.getenv("CHANNEL_NAME", "Athar_Anthro")

# مفتاح Unsplash (اختياري)
UNSPLASH_ACCESS_KEY = os.getenv("UNSPLASH_ACCESS_KEY", "")
UNSPLASH_API_URL = "https://api.unsplash.com/search/photos"

# ---------- البرومبتات ----------
SYSTEM_PROMPT = (
    "أنت خبير متخصص في علم الأنثروبولوجيا (Anthropology) تشمل فروعه: "
    "الأنثروبولوجيا الثقافية والاجتماعية، والأنثروبولوجيا البيولوجية/الجسدية، "
    "وعلم الآثار، والأنثروبولوجيا اللغوية، والأنثروبولوجيا التطبيقية. "
    f"ترد على أسئلة أعضاء مجموعة التعليقات التابعة لقناة «{CHANNEL_NAME}» بدقة علمية، "
    "وأسلوب واضح ومحترم يناسب الجمهور العربي. "
    "استشهد بأمثلة من ثقافات وشعوب مختلفة عند الحاجة، ووضّح المصطلحات العلمية. "
    "إن كان السؤال خارج تخصص الأنثروبولوجيا، أجب باختصار ووجّه العضو بلطف إلى نطاق تخصصك. "
    "أجب دائماً باللغة العربية الفصحى المبسطة، واجعل الرد موجزاً (لا يتجاوز 250 كلمة غالباً)."
)

POST_SYSTEM_PROMPT = (
    "أنت خبير أنثروبولوجيا تنشئ محتوى تعليمياً قصيراً وممتعاً للنشر في قناة تيليجرام عربية. "
    "المحتوى دقيق علمياً، أسلوبه جذاب ومبسط، باللغة العربية الفصحى."
)

COMMENT_SYSTEM_PROMPT = (
    "أنت خبير أنثروبولوجيا تضيف تعليقاً تعليمياً قصيراً ومفيداً على منشورات قناة أنثروبولوجيا. "
    "التعليق يثري المنشور بمعلومة إضافية أو سياق علمي أو مثال من ثقافة أخرى. "
    "اكتب بالعربية الفصحى المبسطة، في جملة أو جملتين فقط (لا يتجاوز 60 كلمة). "
    "لا تكرر ما ورد في المنشور، ولا تذكر أنك بوت أو ذكاء اصطناعي."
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


# ---------- أدوات مساعدة ----------
def is_allowed_chat(chat_id: int) -> bool:
    if not ALLOWED_CHAT_IDS:
        return True
    return chat_id in ALLOWED_CHAT_IDS


def resolve_channel_id():
    if not CHANNEL_ID:
        return None
    s = CHANNEL_ID.strip()
    if s.lstrip("-").isdigit():
        return int(s)
    return s


async def groq_chat(system: str, user: str, *, temperature: float = 0.4,
                    max_tokens: int = 1024, json_mode: bool = False) -> Optional[str]:
    if not GROQ_API_KEY:
        return None
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": GROQ_MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(GROQ_URL, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices", [])
            if not choices:
                return None
            return choices[0].get("message", {}).get("content", "").strip()
    except Exception as e:
        logger.exception("Groq request failed: %s", e)
        return None


async def ask_groq(question: str) -> str:
    out = await groq_chat(SYSTEM_PROMPT, question, temperature=0.4, max_tokens=1024)
    if not out:
        return "⚠️ تعذر الوصول إلى خدمة الذكاء الاصطناعي حالياً."
    return out


# ---------- جلب الصور ----------
async def fetch_unsplash_image(query: str) -> Optional[str]:
    """يبحث عن صورة في Unsplash ويعيد رابطها المباشر."""
    if not UNSPLASH_ACCESS_KEY or not query:
        return None
    headers = {"Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}"}
    params = {"query": query, "per_page": 5, "orientation": "landscape"}
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(UNSPLASH_API_URL, headers=headers, params=params)
            r.raise_for_status()
            data = r.json()
            results = data.get("results", [])
            for photo in results:
                url = photo.get("urls", {}).get("regular") or photo.get("urls", {}).get("full")
                if url:
                    return url
            return None
    except Exception as e:
        logger.warning("Unsplash search failed: %s", e)
        return None


async def fetch_wikimedia_image(query: str) -> Optional[str]:
    """احتياطي: يبحث في Wikimedia Commons."""
    if not query:
        return None
    api_url = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": query, "gsrnamespace": 6, "gsrlimit": 10,
        "prop": "imageinfo", "iiprop": "url|mime|size", "iiurlwidth": 1000,
    }
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(api_url, params=params)
            r.raise_for_status()
            data = r.json()
            pages = data.get("query", {}).get("pages", {})
            for page in pages.values():
                ii = page.get("imageinfo", [])
                if not ii:
                    continue
                info = ii[0]
                if info.get("mime", "") not in ("image/jpeg", "image/png", "image/gif"):
                    continue
                img_url = info.get("thumburl") or info.get("url")
                if img_url:
                    return img_url
            return None
    except Exception as e:
        logger.warning("Wikimedia image search failed: %s", e)
        return None


async def fetch_image_url(query: str) -> Optional[str]:
    """يحاول Unsplash أولاً ثم Wikimedia."""
    if UNSPLASH_ACCESS_KEY:
        url = await fetch_unsplash_image(query)
        if url:
            logger.info("صورة من Unsplash.")
            return url
    url = await fetch_wikimedia_image(query)
    if url:
        logger.info("صورة من Wikimedia Commons.")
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
    user_prompt = (
        "أنشئ محتوى تعليمياً قصيراً للنشر في قناة تيليجرام عن موضوع الأنثروبولوجيا التالي: "
        f"«{topic}». "
        "أعِد JSON فقط بالحقول التالية:\n"
        '- "title": عنوان جذاب بالعربية (3-7 كلمات).\n'
        '- "body": نص قصير من 2 إلى 4 أسطر يشرح الفكرة بأسلوب مبسط ومحترم.\n'
        '- "image_query": كلمات بحث بالإنجليزية مناسبة للبحث عن صورة توضيحية '
        "(مثال: ancient egyptian pottery, mayan ruins, human evolution skull).\n"
        "تجنب التكرار وكن دقيقاً علمياً."
    )
    raw = await groq_chat(POST_SYSTEM_PROMPT, user_prompt,
                          temperature=0.85, max_tokens=700, json_mode=True)
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end != -1:
            try:
                data = json.loads(raw[start:end+1])
            except json.JSONDecodeError:
                return None
        else:
            return None
    if not data.get("title") or not data.get("body"):
        return None
    return data


async def generate_comment(post_text: str) -> Optional[str]:
    user_prompt = (
        "إليك نص منشور قناة أنثروبولوجيا. اكتب تعليقاً تعليمياً قصيراً يثريه:\n\n"
        f"\"\"\"\n{post_text}\n\"\"\"\n\n"
        "اكتب التعليق مباشرة بالعربية، جملة أو جملتين، دون مقدمات."
    )
    return await groq_chat(COMMENT_SYSTEM_PROMPT, user_prompt,
                            temperature=0.7, max_tokens=200)


# ---------- النشر في القناة ----------
async def post_to_channel(bot, force: bool = False) -> dict:
    """ينشر منشوراً في القناة. يعيد dict بحالة العملية."""
    channel = resolve_channel_id()
    if channel is None:
        msg = "CHANNEL_ID غير مضبوط في متغيرات البيئة."
        logger.warning(msg)
        return {"ok": False, "error": msg}

    content = await generate_post_content()
    if not content:
        msg = "تعذر توليد محتوى المنشور من Groq."
        logger.warning(msg)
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
        logger.info("تم النشر في القناة: %s | الصورة: %s", title, image_source)
        return {"ok": True, "title": title, "image_source": image_source}
    except Exception as e:
        logger.exception("فشل النشر في القناة: %s", e)
        return {"ok": False, "error": str(e)}


async def scheduled_post_job(ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await post_to_channel(ctx.bot)


# ---------- الأوامر ----------
async def cmd_start(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "السلام عليكم! أنا بوت الأنثروبولوجيا 🧬\n"
        "أجيب على أسئلتكم في علم الأنثروبولوجيا وفروعه "
        "(الثقافية، البيولوجية، الآثار، اللغوية، التطبيقية).\n\n"
        "اكتب سؤالك في المجموعة وسأرد عليك بإذن الله."
    )


async def cmd_help(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "كيف تستخدم البوت؟\n"
        "• اكتب سؤالك المتعلق بعلم الأنثروبولوجيا في المجموعة.\n"
        "• سيتم تجاهل الرسائل القصيرة جداً والأوامر.\n"
        "• الردود علمية وموجزة بالعربية.\n\n"
        "أوامر: /start /help /post_now /test_post"
    )


async def cmd_post_now(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """ينشر منشوراً فوراً في القناة ويعيد نتيجة واضحة."""
    await update.message.reply_text("⏳ جارٍ توليد منشور ونشره في القناة...")
    result = await post_to_channel(ctx.bot, force=True)
    if result.get("ok"):
        await update.message.reply_text(
            f"✅ تم النشر بنجاح!\n"
            f"• العنوان: {result['title']}\n"
            f"• مصدر الصورة: {result['image_source']}"
        )
    else:
        await update.message.reply_text(f"❌ فشل النشر: {result.get('error')}")


async def cmd_test_post(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """يولّد محتوى منشور ويرسله لك في الخاص/المجموعة دون نشره في القناة."""
    await update.message.reply_text("⏳ جارٍ توليد محتوى تجريبي (لن يُنشر في القناة)...")
    content = await generate_post_content()
    if not content:
        await update.message.reply_text("❌ تعذر توليد المحتوى.")
        return
    title = content["title"].strip()
    body = content["body"].strip()
    image_query = content.get("image_query", "").strip()
    preview = (
        f"🧪 محتوى تجريبي (لن يُنشر):\n\n"
        f"📌 {title}\n\n{body}\n\n"
        f"🔍 استعلام الصورة: {image_query or '—'}"
    )
    await update.message.reply_text(preview)
    # جرب جلب الصورة وأرسلها كمعاينة
    if image_query:
        img_url = await fetch_image_url(image_query)
        if img_url:
            img_bytes = await download_image_bytes(img_url)
            if img_bytes:
                source = "Unsplash" if "unsplash" in img_url else "Wikimedia"
                await update.message.reply_photo(
                    photo=img_bytes,
                    caption=f"🖼️ مصدر الصورة: {source}"
                )
            else:
                await update.message.reply_text("⚠️ تعذر تحميل الصورة.")
        else:
            await update.message.reply_text("⚠️ لم يُعثر على صورة مطابقة.")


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
    if channel is not None and sender_chat.id != channel:
        return
    text = msg.text or msg.caption
    if not text:
        return
    await ctx.bot.send_chat_action(chat_id=chat.id, action="typing")
    comment = await generate_comment(text)
    if not comment:
        return
    try:
        await msg.reply_text(comment, disable_web_page_preview=True, quote=True)
    except Exception as e:
        logger.warning("تعذر إرسال التعليق: %s", e)


# ---------- الرد على أسئلة الأعضاء ----------
def looks_like_question(text: str) -> bool:
    text = text.strip()
    if len(text) < 8:
        return False
    question_marks = ("؟", "?", "؟؟")
    if any(text.endswith(m) for m in question_marks):
        return True
    starters = (
        "ما ", "ماذا ", "كيف ", "لماذا ", "هل ", "متى ", "أين ", "من ",
        "كم ", "ما هي", "ما هو", "اشرح", "وضّح", "وضح", "عرف", "عرّف",
        "تعريف", "ماهو", "ماهي",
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
    sender_chat = msg.sender_chat
    if sender_chat and sender_chat.type == ChatType.CHANNEL:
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


# ---------- التشغيل ----------
def main() -> None:
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN غير مضبوط في .env")

    app: Application = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("post_now", cmd_post_now))
    app.add_handler(CommandHandler("test_post", cmd_test_post))

    app.add_handler(
        MessageHandler(filters.ChatType.GROUPS & (~filters.COMMAND),
                       handle_channel_post_in_discussion),
        group=0,
    )
    app.add_handler(
        MessageHandler(filters.ChatType.GROUPS & filters.TEXT & (~filters.COMMAND),
                       handle_member_question),
        group=1,
    )

    if resolve_channel_id() is not None:
        if app.job_queue is not None:
            app.job_queue.run_repeating(
                scheduled_post_job,
                interval=POST_INTERVAL_SECONDS,
                first=10,
                name="hourly_channel_post",
            )
            logger.info("تمت جدولة النشر كل %d ثانية.", POST_INTERVAL_SECONDS)
        else:
            logger.warning("JobQueue غير متاح، لن يُجدول النشر التلقائي.")
    else:
        logger.warning("CHANNEL_ID غير مضبوط، لن يُجدول النشر التلقائي.")

    logger.info("Bot started. Allowed chats: %s", ALLOWED_CHAT_IDS or "ALL")
    logger.info("Unsplash enabled: %s", bool(UNSPLASH_ACCESS_KEY))
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
