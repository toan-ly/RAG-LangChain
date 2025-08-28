import torch
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig, 
    pipeline,
)
from langchain.llms.huggingface_pipeline import HuggingFacePipeline

quant_config = BitsAndBytesConfig(
    load_in_4bit=True, # Enable 4-bit quantization
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

def get_hf_llm(
    model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
    max_new_tokens: int = 1024,
    **kwargs
) -> HuggingFacePipeline:
    """
    Load Hugging Face causal language model wrapped in LangChain's HuggingFacePipeline.
    """

    # Load model
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            low_cpu_mem_usage=True,
        )
    except Exception as e:
        raise RuntimeError(f"Error loading model {model_name}: {e}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Build HF pipeline
    model_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
        device="auto"
    )

    llm = HuggingFacePipeline(
        pipeline=model_pipeline,
        model_kwargs=kwargs
    )

    return llm