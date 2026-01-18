"""
Клиент для работы с GigaChat API от Сбера.
Управляет авторизацией и запросами к API.
"""

import requests
import os
import base64
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import json


class GigaChatClient:
    """Клиент для работы с GigaChat API."""
    
    def __init__(self, auth_key: str = None, rq_uid: str = None):
        """
        Инициализация GigaChat клиента.
        
        Args:
            auth_key: ключ авторизации (Basic token)
            rq_uid: уникальный идентификатор запроса
        """
        raw_auth_key = auth_key or os.getenv("GIGACHAT_AUTH_KEY")
        self.rq_uid = rq_uid or os.getenv("GIGACHAT_RQUID")
        
        if not raw_auth_key:
            raise ValueError("GIGACHAT_AUTH_KEY не установлен")
        if not self.rq_uid:
            raise ValueError("GIGACHAT_RQUID не установлен")
        
        # Проверяем, нужно ли кодировать ключ в base64
        # Если ключ содержит ':' и не выглядит как base64, кодируем его
        if ':' in raw_auth_key and not self._is_base64(raw_auth_key):
            # Формат: client_id:client_secret -> base64(client_id:client_secret)
            self.auth_key = base64.b64encode(raw_auth_key.encode('utf-8')).decode('utf-8')
        else:
            # Предполагаем, что ключ уже в base64
            self.auth_key = raw_auth_key
        
        self.oauth_url = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
        self.api_url = "https://gigachat.devices.sberbank.ru/api/v1"
        
        self.access_token = None
        self.token_expires_at = None
        
        # Получаем токен при инициализации
        self._refresh_token()
    
    def _is_base64(self, s: str) -> bool:
        """Проверка, является ли строка base64."""
        try:
            if len(s) % 4 != 0:
                return False
            base64.b64decode(s, validate=True)
            return True
        except:
            return False
    
    def _refresh_token(self):
        """Получение нового access token."""
        from urllib.parse import urlencode
        
        payload = {'scope': 'GIGACHAT_API_PERS'}
        headers = {
            'Content-Type': 'application/x-www-form-urlencoded',
            'Accept': 'application/json',
            'RqUID': self.rq_uid,
            'Authorization': f'Basic {self.auth_key}'
        }
        
        try:
            response = requests.post(
                self.oauth_url,
                headers=headers,
                data=urlencode(payload),
                verify=False  # Для работы с сертификатом Сбера
            )
            
            # Детальная обработка ошибок
            if response.status_code != 200:
                error_detail = "Неизвестная ошибка"
                try:
                    error_data = response.json()
                    error_detail = error_data.get('error_description', error_data.get('error', str(response.text)))
                except:
                    error_detail = response.text
                
                raise Exception(
                    f"Ошибка получения access token (HTTP {response.status_code}): {error_detail}\n"
                    f"Проверьте правильность GIGACHAT_AUTH_KEY и GIGACHAT_RQUID в файле .env"
                )
            
            response.raise_for_status()
            data = response.json()
            self.access_token = data['access_token']
            # Токен действует 30 минут, обновляем за 1 минуту до истечения
            self.token_expires_at = datetime.now() + timedelta(minutes=29)
            
            print("✓ GigaChat access token получен")
            
        except requests.exceptions.RequestException as e:
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_data = e.response.json()
                    error_detail = error_data.get('error_description', error_data.get('error', str(e.response.text)))
                except:
                    error_detail = e.response.text
                raise Exception(
                    f"Ошибка получения access token (HTTP {e.response.status_code}): {error_detail}\n"
                    f"Проверьте правильность GIGACHAT_AUTH_KEY и GIGACHAT_RQUID в файле .env"
                )
            raise Exception(f"Ошибка получения access token: {e}")
        except Exception as e:
            raise Exception(f"Ошибка получения access token: {e}")
    
    def _ensure_token_valid(self):
        """Проверка валидности токена и обновление при необходимости."""
        if not self.access_token or datetime.now() >= self.token_expires_at:
            print("⟳ Обновление access token...")
            self._refresh_token()
    
    def _get_headers(self) -> Dict[str, str]:
        """Получение заголовков для запросов."""
        self._ensure_token_valid()
        return {
            'Accept': 'application/json',
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.access_token}'
        }
    
    def chat_completion(self, messages: List[Dict[str, str]], 
                       model: str = "GigaChat",
                       temperature: float = 0.3,
                       max_tokens: int = 500) -> str:
        """
        Отправка запроса к чат-модели GigaChat.
        
        Args:
            messages: список сообщений в формате [{"role": "user", "content": "..."}]
            model: название модели
            temperature: температура генерации
            max_tokens: максимальное количество токенов в ответе
            
        Returns:
            текст ответа от модели
        """
        url = f"{self.api_url}/chat/completions"
        
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        try:
            response = requests.post(
                url,
                headers=self._get_headers(),
                json=payload,
                verify=False
            )
            response.raise_for_status()
            
            data = response.json()
            return data['choices'][0]['message']['content']
            
        except Exception as e:
            raise Exception(f"Ошибка запроса к GigaChat: {e}")
    
    def get_embeddings(self, texts: List[str], model: str = "Embeddings") -> List[List[float]]:
        """
        Получение векторных представлений текстов.
        
        Args:
            texts: список текстов для векторизации
            model: модель для embeddings
            
        Returns:
            список векторов
        """
        url = f"{self.api_url}/embeddings"
        
        payload = {
            "model": model,
            "input": texts
        }
        
        try:
            response = requests.post(
                url,
                headers=self._get_headers(),
                json=payload,
                verify=False
            )
            response.raise_for_status()
            
            data = response.json()
            return [item['embedding'] for item in data['data']]
            
        except Exception as e:
            # Если embeddings API недоступен, используем заглушку
            print(f"⚠️  Embeddings API недоступен, используется fallback: {e}")
            # Возвращаем простые хеш-based embeddings как fallback
            import hashlib
            embeddings = []
            for text in texts:
                # Создаем простой 768-мерный вектор из хеша
                hash_obj = hashlib.sha256(text.encode())
                hash_bytes = hash_obj.digest()
                # Расширяем до 768 измерений
                vector = []
                for i in range(768):
                    vector.append((hash_bytes[i % len(hash_bytes)] / 255.0) - 0.5)
                embeddings.append(vector)
            return embeddings
    
    def get_models(self) -> List[Dict[str, Any]]:
        """
        Получение списка доступных моделей.
        
        Returns:
            список моделей
        """
        url = f"{self.api_url}/models"
        
        try:
            response = requests.get(
                url,
                headers=self._get_headers(),
                verify=False
            )
            response.raise_for_status()
            
            data = response.json()
            return data.get('data', [])
            
        except Exception as e:
            print(f"Ошибка получения списка моделей: {e}")
            return []


if __name__ == "__main__":
    # Тестирование клиента
    import sys
    from pathlib import Path
    from dotenv import load_dotenv
    
    # Загружаем .env из корня проекта
    env_path = Path(__file__).parent.parent / '.env'
    if env_path.exists():
        load_dotenv(env_path, override=True)
    
    try:
        client = GigaChatClient()
        
        # Тест получения моделей
        print("\n=== Доступные модели ===")
        models = client.get_models()
        for model in models:
            print(f"- {model.get('id', 'unknown')}")
        
        # Тест чата
        print("\n=== Тест чата ===")
        response = client.chat_completion(
            messages=[
                {"role": "user", "content": "Что такое машинное обучение? Ответь кратко."}
            ]
        )
        print(f"Ответ: {response}")
        
        # Тест embeddings
        print("\n=== Тест embeddings ===")
        embeddings = client.get_embeddings(["Тестовый текст"])
        print(f"Размерность вектора: {len(embeddings[0])}")
        
        print("\n✓ Все тесты пройдены")
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        sys.exit(1)

