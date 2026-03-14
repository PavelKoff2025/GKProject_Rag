"""
Telegram-бот для RAG-ассистента.

Бот использует те же компоненты, что и консольное приложение:
- EmbeddingStore / ChromaDB
- RAGAssistant (OpenAI)
- ResponseCache
- DBLogger (SQLite)
"""

import os
from typing import Tuple

from dotenv import load_dotenv
import telebot  # type: ignore[reportMissingImports]

from main import initialize_system, answer_question
from rag import RAGAssistant
from cache import ResponseCache
from db_logger import DBLogger


def _init_components() -> Tuple[RAGAssistant, ResponseCache, DBLogger]:
    """
    Инициализирует компоненты RAG-системы и возвращает их.
    """
    _, rag_assistant, cache, logger = initialize_system()
    return rag_assistant, cache, logger


def create_bot() -> telebot.TeleBot:
    """
    Создает и настраивает экземпляр Telegram-бота.
    """
    # Загружаем .env из папки Урок_PEr07, даже если запуск из другой директории
    script_dir = os.path.dirname(os.path.abspath(__file__))
    load_dotenv(os.path.join(script_dir, ".env"))

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError(
            "Не задан TELEGRAM_BOT_TOKEN в .env. "
            "Добавьте TELEGRAM_BOT_TOKEN=ваш_токен_от_BotFather"
        )

    bot = telebot.TeleBot(token, parse_mode="HTML")
    rag_assistant, cache, logger = _init_components()

    WELCOME = (
        "Добро пожаловать в RAG-ассистента!\n\n"
        "Я могу отвечать на ваши вопросы, используя базу знаний.\n\n"
        "Доступные команды:\n"
        "/help - показать справку\n"
        "/stats - статистика системы\n"
        "/logs - получить логи в CSV формате\n\n"
        "Просто напишите мне вопрос, и я постараюсь на него ответить!"
    )

    @bot.message_handler(commands=["start"])
    def handle_start(message: telebot.types.Message) -> None:
        bot.reply_to(message, WELCOME)

    @bot.message_handler(commands=["help"])
    def handle_help(message: telebot.types.Message) -> None:
        bot.reply_to(message, WELCOME)

    @bot.message_handler(commands=["stats"])
    def handle_stats(message: telebot.types.Message) -> None:
        docs_count = rag_assistant.embedding_store.collection.count()
        cache_size = cache.size()
        model = rag_assistant.model
        stats = logger.get_stats()
        text = (
            "📊 СТАТИСТИКА СИСТЕМЫ:\n\n"
            "📚 База знаний:\n"
            f"• Документов в ChromaDB: {docs_count}\n"
            f"• Модель LLM: {model}\n\n"
            "💾 Кеш:\n"
            f"• Записей в кеше: {cache_size}\n\n"
            "📝 Логи:\n"
            f"• Всего запросов: {stats['total_requests']}\n"
            f"• Из кеша: {stats['from_cache']}\n"
            f"• Уникальных пользователей: {stats['unique_users']}\n"
            f"• Среднее время ответа: {stats['avg_response_time_ms']} мс"
        )
        bot.reply_to(message, text)

    @bot.message_handler(commands=["logs"])
    def handle_logs(message: telebot.types.Message) -> None:
        try:
            csv_content = logger.get_logs_csv()
            if not csv_content.strip():
                bot.reply_to(message, "Логов пока нет.")
                return
            # Отправляем как документ (CSV)
            import io
            buf = io.BytesIO(csv_content.encode("utf-8-sig"))
            buf.name = "logs.csv"
            bot.send_document(
                message.chat.id,
                buf,
                caption="Логи взаимодействий в CSV формате",
                reply_to_message_id=message.message_id,
            )
        except Exception as e:
            bot.reply_to(message, f"Ошибка при получении логов: {e}")

    @bot.message_handler(content_types=["text"])
    def handle_query(message: telebot.types.Message) -> None:
        query = (message.text or "").strip()
        if not query:
            return

        bot.send_chat_action(message.chat.id, "typing")

        user_id = str(message.from_user.id) if message.from_user else None
        answer = answer_question(
            query=query,
            rag_assistant=rag_assistant,
            cache=cache,
            logger=logger,
            user_id=user_id,
        )

        # Telegram ограничивает длину сообщения ~4096 символов
        max_len = 4000
        if len(answer) <= max_len:
            bot.reply_to(message, answer)
        else:
            # Разбиваем длинный ответ на части
            for i in range(0, len(answer), max_len):
                bot.reply_to(message, answer[i : i + max_len])

    return bot


def run_bot() -> None:
    """
    Точка входа для запуска бота.
    """
    bot = create_bot()
    print("🤖 Telegram-бот запущен. Ожидание сообщений...")
    bot.infinity_polling()


if __name__ == "__main__":
    run_bot()

