

from openai import OpenAI
import httpx
import json




try:
    from modelscope import pipeline as ms_pipeline, GenerationConfig
    _MODELSCOPE_AVAILABLE = True
except ImportError:
    _MODELSCOPE_AVAILABLE = False
    ms_pipeline = None





_DEFAULT_TEMPERATURE_CODE  = 0.001  
_DEFAULT_TEMPERATURE_JSON  = 0.001  
_DEFAULT_TEMPERATURE_FALLBACK = 0.001
_DEFAULT_MAX_TOKENS        = 20000  


_DEFAULT_TOP_P = None




_THINKING_ENABLED_MODELS = frozenset({
    
    "qwen3-max",
    "qwen3-8b",
    "qwq-32b",
    "o3-mini",
    "o4-mini",
    "qwen3.6-27b",
    "qwen3-32b",
    "qwen3.5-72b",
    "qwen3.5-27b",
    "qwen3.5-35b-a3b",
    
    "gemini-3.1-pro-preview",  
})


_DEEPSEEK_MODELS = frozenset({
    "deepseek-reasoner",
    "deepseek-v4-pro",  
})
_LOCAL_MODELS = frozenset({"gpt-oss-20b"})  
_LOCAL_MODEL_PATH: dict[str, str] = {
    "gpt-oss-20b": "hhl/gpt-oss-20b",
}




_GPT_AGGREGATOR_MODELS = frozenset({
    "gpt-5.4-mini",
})
_GPT_AGGREGATOR_BASE_URL = "https://api.ofox.ai/v1"





_GEMINI_AGGREGATOR_MODELS = frozenset({
    "gemini-3-flash-preview",
    "gemini-3.1-pro-preview",  
})
_GEMINI_AGGREGATOR_BASE_URL = "https://cloud.dataeyes.ai/v1"


def _model_provider(model_name: str) -> str:
    if model_name in _DEEPSEEK_MODELS:
        return "deepseek"
    if model_name in _GPT_AGGREGATOR_MODELS:
        return "gpt_aggregator"
    if model_name in _GEMINI_AGGREGATOR_MODELS:
        return "gemini_aggregator"
    return "dashscope"  


def _supports_thinking(model_name: str) -> bool:
    m = model_name.lower()
    return m in _THINKING_ENABLED_MODELS


def _build_thinking_kwargs(model_name: str, enable_thinking: bool) -> dict:
    
    if not enable_thinking or not _supports_thinking(model_name):
        return {}
    provider = _model_provider(model_name)
    if provider == "deepseek":
        return {
            "extra_body": {"thinking": {"type": "enabled"}},
            "reasoning_effort": "high",
        }
    if provider == "gemini_aggregator":
        
        
        
        
        return {}
    return {"extra_body": {"enable_thinking": True}}






class _ModelScopeClient:
    

    def __init__(self, model_path: str, torch_dtype: str = "auto", device_map: str = "auto"):
        if not _MODELSCOPE_AVAILABLE:
            raise RuntimeError("modelscope is not installed. Run: pip install modelscope")
        self._pipe = ms_pipeline(
            "text-generation",
            model=model_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )

    def _messages_to_prompt(self, messages: list[dict]) -> str:
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                parts.append(f"<system>\n{content}\n</system>")
            else:
                parts.append(f"<|user|>\n{content}\n<|assistant|>")
        return "\n".join(parts) + "\n<|assistant|>\n"

    def chat_completions_create(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int = _DEFAULT_MAX_TOKENS,
        temperature: float = 0.001,
        stop=None,
        stream: bool = False,
        **extra_kwargs,
    ) -> dict:
        
        prompt = self._messages_to_prompt(messages)
        outputs = self._pipe(
            prompt,
            generation_config=GenerationConfig(
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=(temperature > 0),
            ),
        )
        generated = outputs[0]["generated_text"]
        assistant_reply = generated.split("<|assistant|>")[-1].strip()
        return type(
            "ChatCompletion",
            (),
            {
                "choices": [
                    type("Choice", (), {
                        "message": type("Message", (), {"content": assistant_reply})()
                    })()
                ]
            },
        )()





_ms_clients: dict[str, _ModelScopeClient] = {}


def _get_ms_client(model_name: str) -> _ModelScopeClient:
    if model_name not in _ms_clients:
        model_path = _LOCAL_MODEL_PATH.get(model_name)
        if not model_path:
            raise ValueError(f"No ModelScope path registered for model: {model_name}")
        _ms_clients[model_name] = _ModelScopeClient(model_path)
    return _ms_clients[model_name]





def _post_process_code(full_content: str, reasoning_content: str) -> dict:
    ontent = full_content.strip()
    if "<think>" in content:
        content = content.split("<think>")[1].split("</think>")[0].strip()
    code = content
    lowered = content.lower()
    if "```python" in lowered:
        try:
            code = content.split("```python", 1)[1].split("```", 1)[0].strip()
        except Exception:
            code = content
    elif "```" in lowered:
        try:
            code = content.split("```", 1)[1].split("```", 1)[0].strip()
        except Exception:
            code = content
    return {
        "code": code.strip(),
        "thinking": reasoning_content.strip(),
    }


def _gemini_aggregator_sse_collect(
    client,
    messages: list,
    model_name: str,
    max_tokens: int,
    temperature: float,
    top_p: float | None,
    return_raw: bool = False,
) -> dict | str:
    
    
    base_url = str(client.base_url).rstrip("/")
    if not base_url.endswith("/chat/completions"):
        url = f"{base_url}/chat/completions"
    else:
        url = base_url
    api_key = client.api_key

    payload = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if top_p is not None:
        payload["top_p"] = top_p

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    full_content = ""
    reasoning_content = ""
    try:
        with httpx.stream(
            "POST", url, json=payload, headers=headers,
            timeout=httpx.Timeout(connect=15.0, read=180.0, write=30.0, pool=30.0),
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                if line.startswith("data:"):
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    full_content += str(delta.get("content") or "")
                    reasoning_content += str(delta.get("reasoning_content") or "")
    except Exception as e:
        print(f"[gemini_aggregator] stream error: {type(e).__name__}: {e}")
        return {"code": "", "thinking": f"Error: {str(e)}"}

    if return_raw:
        return full_content
    return _post_process_code(full_content, reasoning_content)


def get_model_response(
    client,
    prompt: str,
    model_name: str,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    stop=None,
    is_code_generation: bool = False,
    system_content: str | None = None,
    enable_thinking: bool = True,
) -> dict | str:
    
    
    
    if system_content is not None:
        pass  
    elif is_code_generation:
        from phases.phase3 import PHASE3_SYSTEM_ROLE
        system_content = PHASE3_SYSTEM_ROLE
    else:
        from phases.phase1 import PHASE1_SYSTEM_ROLE
        system_content = PHASE1_SYSTEM_ROLE

    
    if temperature is None:
        temperature = _DEFAULT_TEMPERATURE_CODE if is_code_generation else _DEFAULT_TEMPERATURE_JSON

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": prompt}
    ]

    
    if model_name in _LOCAL_MODELS:
        ms_client = _get_ms_client(model_name)
        resp = ms_client.chat_completions_create(
            model=model_name,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop,
            stream=False,
        )
        return resp.choices[0].message.content

    if is_code_generation:
        
        
        provider = _model_provider(model_name)
        print(f"[httpx] gemini_aggregator routing: model={model_name} provider={provider} is_code_generation={is_code_generation}")
        if provider == "gemini_aggregator":
            return _gemini_aggregator_sse_collect(
                client=client,
                messages=messages,
                model_name=model_name,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                return_raw=False,  
            )
        try:
            extra_kwargs = {}
            if top_p is not None:
                extra_kwargs["top_p"] = top_p
            extra_kwargs.update(_build_thinking_kwargs(model_name, enable_thinking))

            response_stream = client.chat.completions.create(
                model=model_name,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
                **extra_kwargs
            )
            full_content = ""
            reasoning_content = ""
            for chunk in response_stream:
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    current_content = getattr(delta, 'content', '') or ''
                    full_content += str(current_content)
                    current_reasoning = getattr(delta, 'reasoning_content', '') or ''
                    reasoning_content += str(current_reasoning)

            return _post_process_code(full_content, reasoning_content)
        except Exception as e:
            print(f"Error calling model {model_name}: {e}")
            return {"code": "", "thinking": f"Error: {str(e)}"}
    else:
        
        
        provider = _model_provider(model_name)
        print(f"[httpx] gemini_aggregator routing: model={model_name} provider={provider} is_code_generation={is_code_generation}")
        if provider == "gemini_aggregator":
            return _gemini_aggregator_sse_collect(
                client=client,
                messages=messages,
                model_name=model_name,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                return_raw=True,  
            )
        try:
            extra_kwargs = {}
            if top_p is not None:
                extra_kwargs["top_p"] = top_p
            extra_kwargs.update(_build_thinking_kwargs(model_name, enable_thinking))

            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
                stream=False,
                **extra_kwargs
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error calling model {model_name}: {e}")
            return str(e)






def is_local_model(model_name: str) -> bool:
    return model_name in _LOCAL_MODELS


def register_local_model(model_name: str, model_path: str) -> None:
    _LOCAL_MODELS.add(model_name)
    _LOCAL_MODEL_PATH[model_name] = model_path


def is_gpt_aggregator_model(model_name: str) -> bool:
    return model_name in _GPT_AGGREGATOR_MODELS


def get_gpt_aggregator_base_url() -> str:
    return _GPT_AGGREGATOR_BASE_URL


def is_gemini_aggregator_model(model_name: str) -> bool:
    return model_name in _GEMINI_AGGREGATOR_MODELS


def get_gemini_aggregator_base_url() -> str:
    return _GEMINI_AGGREGATOR_BASE_URL


def make_client(model_name: str):
    
    if is_local_model(model_name):
        return _get_ms_client(model_name)
    return None
