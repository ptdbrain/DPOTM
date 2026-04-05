import json
import os


def _load_dotenv_if_available():
    try:
        from dotenv import load_dotenv
    except Exception:
        return
    env_path = os.path.join(os.getcwd(), ".env")
    if os.path.isfile(env_path):
        load_dotenv(env_path)


def _sanitize_for_json(value):
    if isinstance(value, str):
        # Ensure we don't pass problematic surrogate/control chars to JSON payload.
        return value.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(v) for v in value]
    return value


def _extract_json_object(text):
    if not isinstance(text, str):
        raise ValueError("Response content is not a string.")
    text = text.strip()
    if not text:
        raise ValueError("Empty response content.")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise


class LLMClient:
    def __init__(self, model="gpt-4o"):
        _load_dotenv_if_available()
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")

        self.sdk_mode = None
        self.client = None

        # Prefer OpenAI SDK v1+ API.
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key)
            self.sdk_mode = "v1"
        except Exception:
            # Fallback for legacy OpenAI SDK (0.x) used in older environments.
            try:
                import openai as openai_legacy

                if not hasattr(openai_legacy, "ChatCompletion"):
                    raise RuntimeError("Legacy OpenAI SDK does not expose ChatCompletion.")
                openai_legacy.api_key = api_key
                self.client = openai_legacy
                self.sdk_mode = "legacy"
            except Exception as exc:
                raise RuntimeError(
                    "OpenAI SDK is incompatible or unavailable. "
                    "Install openai>=1.0.0 (recommended) or keep legacy openai 0.x."
                ) from exc

        self.model = model

    def call_function(self, system_prompt, user_prompt, function_name, function_schema):
        if self.sdk_mode == "v1":
            safe_system = _sanitize_for_json(system_prompt)
            safe_user = _sanitize_for_json(user_prompt)
            safe_schema = _sanitize_for_json(function_schema)
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": function_name,
                        "description": safe_schema.get("description", ""),
                        "parameters": safe_schema["parameters"],
                    },
                }
            ]

            # Primary path: native tool calling.
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": safe_system},
                        {"role": "user", "content": safe_user},
                    ],
                    tools=tools,
                    tool_choice={"type": "function", "function": {"name": function_name}},
                    temperature=0,
                )
                tool_calls = response.choices[0].message.tool_calls
                if not tool_calls:
                    raise RuntimeError("No tool call returned by the model.")
                args_str = tool_calls[0].function.arguments
                return json.loads(args_str)
            except Exception as primary_exc:
                # Fallback path: JSON-mode completion without tool payload.
                required = safe_schema.get("parameters", {}).get("required", [])
                fallback_user = (
                    f"{safe_user}\n\n"
                    f"Return ONLY a valid JSON object for `{function_name}` with required keys: {required}."
                )
                try:
                    fallback_resp = self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": safe_system},
                            {"role": "user", "content": fallback_user},
                        ],
                        response_format={"type": "json_object"},
                        temperature=0,
                    )
                    content = fallback_resp.choices[0].message.content or "{}"
                    data = _extract_json_object(content)
                    for key in required:
                        if key not in data:
                            raise RuntimeError(f"Missing required key in fallback JSON: {key}")
                    return data
                except Exception as fallback_exc:
                    raise RuntimeError(
                        "OpenAI request failed in both tool-calling and JSON-mode fallback."
                    ) from fallback_exc

        if self.sdk_mode == "legacy":
            functions = [
                {
                    "name": function_name,
                    "description": function_schema.get("description", ""),
                    "parameters": function_schema["parameters"],
                }
            ]
            response = self.client.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                functions=functions,
                function_call={"name": function_name},
                temperature=0,
            )
            message = response["choices"][0]["message"]
            function_call = message.get("function_call")
            if not function_call:
                raise RuntimeError("No function_call returned by the model.")
            args_str = function_call.get("arguments", "{}")
            return json.loads(args_str)

        raise RuntimeError("OpenAI client is not initialized correctly.")
