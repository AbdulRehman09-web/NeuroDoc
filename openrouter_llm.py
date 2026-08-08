import json
import requests
from typing import Any, List, Optional
from langchain_core.language_models.llms import LLM  # ✅ Fixed import
from langchain_core.callbacks.manager import CallbackManagerForLLMRun  # ✅ Fixed import
from langchain_core.outputs import Generation, LLMResult  # ✅ Fixed import
from pydantic import Field
import os

class OpenRouterLLM(LLM):
    """Custom LLM wrapper for OpenRouter API"""
    
    openrouter_api_key: str = Field(alias="openrouter_api_key")
    model: str = "openrouter/free"
    temperature: float = 0.0
    max_tokens: int = 1000
    
    @property
    def _llm_type(self) -> str:
        return "openrouter"
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Make API call to OpenRouter"""
        
        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        
        # Handle system/user format
        messages = []
        if "System:" in prompt and "User:" in prompt:
            parts = prompt.split("User:")
            system_part = parts[0].replace("System:", "").strip()
            user_part = parts[1].strip() if len(parts) > 1 else prompt
            
            messages = [
                {"role": "system", "content": system_part},
                {"role": "user", "content": user_part}
            ]
        else:
            messages = [{"role": "user", "content": prompt}]
        
        data = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        
        try:
            response = requests.post(
                url="https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                data=json.dumps(data)
            )
            response.raise_for_status()
            response_json = response.json()
            
            if "error" in response_json:
                raise Exception(f"OpenRouter API error: {response_json['error']}")
            
            return response_json['choices'][0]['message']['content']
        except requests.exceptions.RequestException as e:
            return f"Error calling OpenRouter API: {str(e)}"
    
    def _generate(
        self,
        prompts: List[str],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Generate responses for multiple prompts"""
        generations = []
        for prompt in prompts:
            text = self._call(prompt, stop=stop, run_manager=run_manager, **kwargs)
            generations.append([Generation(text=text)])
        return LLMResult(generations=generations)