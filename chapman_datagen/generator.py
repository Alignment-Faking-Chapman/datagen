import asyncio
import random
import logging
from typing import Optional, List, Dict, Any
from openai import AsyncOpenAI, RateLimitError, APIConnectionError, APIStatusError

logger = logging.getLogger(__name__)

class Generator:
    def __init__(self, api_key: Optional[str], base_url: str, api_type: str = "chat"):
        self.api_type = api_type
        # Initialize client. If api_key is None, AsyncOpenAI will look up OPENAI_API_KEY from env automatically.
        self.client = AsyncOpenAI(
            api_key=api_key or "mock-key",  # Fallback to prevent client validation crash if mocking/stubbing
            base_url=base_url
        )
        if api_key is None and not asyncio.iscoroutinefunction(self.client.with_options):
            # If no API key is specified and it's not in the env, we set a dummy to avoid initialization error,
            # but log a warning.
            import os
            if "OPENAI_API_KEY" not in os.environ:
                logger.warning("No API Key provided in configuration or OPENAI_API_KEY environment variable. Request might fail.")

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
        max_tokens: int = 1000,
        max_retries: int = 5,
        initial_backoff: float = 1.0,
    ) -> dict[str, str]:
        """
        Executes a prompt generation using either Chat Completions or Text Completions API.
        Includes robust retry logic with exponential backoff and jitter.
        Returns a dictionary containing "content" and "reasoning_content" keys.
        """
        retries = 0
        backoff = initial_backoff

        while True:
            try:
                if self.api_type == "chat":
                    chat_messages = []
                    if system_prompt:
                        chat_messages.append({"role": "system", "content": system_prompt})
                    
                    if messages:
                        # Append the pre-structured chat messages directly
                        for msg in messages:
                            chat_messages.append({
                                "role": msg.get("role", "user"),
                                "content": msg.get("content", "")
                            })
                        # Only append prompt as a separate instruction if it differs from the last message's content
                        last_content = chat_messages[-1].get("content") if chat_messages else None
                        if prompt and prompt != last_content:
                            chat_messages.append({"role": "user", "content": prompt})
                    else:
                        chat_messages.append({"role": "user", "content": prompt})

                    response = await self.client.chat.completions.create(
                        model=model,
                        messages=chat_messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        frequency_penalty=1.2,
                        presence_penalty=0.5,
                    )
                    choice = response.choices[0]
                    message = choice.message
                    content = message.content or ""
                    
                    # Extract reasoning content (DeepSeek R1/OpenAI o-series standard)
                    reasoning_content = getattr(message, "reasoning_content", None)
                    if not reasoning_content:
                        reasoning_content = getattr(message, "reasoning", None)
                    if not reasoning_content and hasattr(message, "model_extra"):
                        extra = message.model_extra or {}
                        reasoning_content = extra.get("reasoning_content") or extra.get("reasoning")

                    return {
                        "content": content,
                        "reasoning_content": reasoning_content or ""
                    }
                
                elif self.api_type == "completion":
                    full_prompt = prompt
                    if system_prompt:
                        full_prompt = f"{system_prompt}\n\n{prompt}"

                    response = await self.client.completions.create(
                        model=model,
                        prompt=full_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    choice = response.choices[0]
                    content = choice.text or ""
                    return {
                        "content": content,
                        "reasoning_content": ""
                    }
                
                else:
                    raise ValueError(f"Unsupported api_type: {self.api_type}")

            except (RateLimitError, APIConnectionError, APIStatusError, Exception) as e:
                # If we have reached max retries, propagate the error
                if retries >= max_retries:
                    logger.error(f"Max retries ({max_retries}) reached. Raising error: {e}")
                    raise e
                
                # Check if it's a non-retryable API error (e.g. 401 Unauthorized, 404 Not Found)
                if isinstance(e, APIStatusError) and e.status_code in (400, 401, 403, 404):
                    logger.error(f"Non-retryable API Error {e.status_code}: {e.message}. Aborting request.")
                    raise e

                # Determine backoff time with jitter
                sleep_time = backoff + (random.random() * 0.5 * backoff)
                logger.warning(
                    f"Request failed due to: {e}. Retrying in {sleep_time:.2f} seconds (Attempt {retries + 1}/{max_retries})..."
                )
                
                await asyncio.sleep(sleep_time)
                retries += 1
                backoff *= 2  # Exponential backoff
