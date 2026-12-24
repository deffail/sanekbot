import os
import random
import asyncio
import logging

from aiogram import Bot, Dispatcher, F
from aiogram.types import Message
from groq import Groq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

from config.settings import BOT_TOKEN, GROQ_API_KEY, TARGET_USER_IDS
from config.prompts import SYSTEM_PROMPT, ROAST_STYLES, MOCKERY_PASTAS
from utils.cleaners import clean_transcript, extract_final_response

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
groq_client = Groq(api_key=GROQ_API_KEY)


@dp.message(F.video_note)
async def handle_circle(message: Message):
    if TARGET_USER_IDS:
        is_author = message.from_user.id in TARGET_USER_IDS
        is_forwarded = message.forward_from and message.forward_from.id in TARGET_USER_IDS
        if not (is_author or is_forwarded):
            return

    processing_msg = await message.reply("👀 *Смотрю кружок...*", parse_mode="Markdown")
    file_path = f"circle_{message.message_id}.mp4"

    try:
        tg_file = await bot.get_file(message.video_note.file_id)
        await bot.download_file(tg_file.file_path, file_path)

        raw_duration = message.video_note.duration
        duration = max(1, raw_duration - 1) if raw_duration > 2 else raw_duration

        transcript_text = ""
        try:
            with open(file_path, "rb") as file:
                transcription = await asyncio.to_thread(
                    groq_client.audio.transcriptions.create,
                    file=(file_path, file.read()),
                    model="whisper-large-v3-turbo",
                    language="ru",
                    prompt="Разговорная речь пацанов в чате, сленг, мат, повседневный разговор.",
                    response_format="text"
                )
                raw_text = str(transcription).strip()
                transcript_text = clean_transcript(raw_text)

        except Exception as transcript_err:
            logging.error(f"Ошибка Whisper: {transcript_err}")
            transcript_text = ""

        if not transcript_text:
            transcript_text = "[Абсолютное молчание, сопение в микрофон или фоновый шум]"

        current_style = random.choice(ROAST_STYLES)
        sample_pasta = random.choice(MOCKERY_PASTAS)

        user_prompt = (
            f"Длительность: около {duration} сек.\n"
            f"Расшифровка сказанного: \"{transcript_text}\"\n"
            f"Приём для шутки: {current_style}\n"
            f"Пример шутки: \"{sample_pasta}\"\n\n"
            "Прожарь содержание кружка по-русски. Шути о сказанном, без перехода на личности."
        )

        response = await asyncio.to_thread(
            groq_client.chat.completions.create,
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"{SYSTEM_PROMPT}\n\n"
                        "CRITICAL: Do NOT output any English thinking process, planning, drafting, or <think> blocks. "
                        "Output ONLY the final Russian response directly."
                    )
                },
                {"role": "user", "content": user_prompt}
            ],
            model="openai/gpt-oss-20b",
            temperature=0.7,
            top_p=0.9,
            max_tokens=1000,
        )

        choice_message = response.choices[0].message
        raw_reply = choice_message.content or ""

        reply_text = extract_final_response(raw_reply)
        if not reply_text:
            reply_text = "Кружок есть, а панчлайн взял выходной."

        await message.reply(reply_text)

    except Exception as e:
        logging.error(f"Критическая ошибка обработки кружка: {e}", exc_info=True)
        await message.reply("Не получилось обработать кружок. Попробуй ещё раз.")

    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

        try:
            await processing_msg.delete()
        except Exception:
            pass


async def main():
    logging.info("Бот успешно запущен!")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())