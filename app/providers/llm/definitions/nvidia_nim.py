from app.providers.llm.spec import LLMProviderSpec


PROVIDER = LLMProviderSpec(
    "nvidia_nim",
    "NVIDIA NIM",
    adapter="openai_compatible",
    api_key_url="https://build.nvidia.com/settings/api-keys",
    default_model="meta/llama-3.1-8b-instruct",
    default_base_url="https://integrate.api.nvidia.com/v1",
    model_docs_url="https://build.nvidia.com/models",
    requires_api_key=True,
    show_api_key=True,
)
