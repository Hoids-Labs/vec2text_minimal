from typing import Any

import torch
import transformers
from torch import nn

# T5-only embedders. `gtr_base` / `t5-base` both refer to the encoder of
# `sentence-transformers/gtr-t5-base` (768-dim, mean-pooled).
EMBEDDER_MODEL_NAMES = [
    "gtr_base",
    "gtr_base__random_init",
    "t5-base",
]

FREEZE_STRATEGIES = ["decoder", "encoder_and_decoder", "encoder", "none"]
EMBEDDING_TRANSFORM_STRATEGIES = ["repeat"]


def get_device():
    """
    Function that checks
    for GPU availability and returns
    the appropriate device.
    :return: torch.device
    """
    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    device = torch.device(dev)
    return device


device = get_device()


def disable_dropout(model: nn.Module):
    dropout_modules = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    for m in dropout_modules:
        m.p = 0.0
    print(
        f"Disabled {len(dropout_modules)} dropout modules from model type {type(model)}"
    )


def freeze_params(model: nn.Module):
    total_num_params = 0
    for name, params in model.named_parameters():
        params.requires_grad = False
        total_num_params += params.numel()
    # print(f"Froze {total_num_params} params from model type {type(model)}")


def mean_pool(
    hidden_states: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    B, _S, D = hidden_states.shape
    unmasked_outputs = hidden_states * attention_mask[..., None]
    pooled_outputs = unmasked_outputs.sum(dim=1) / attention_mask.sum(dim=1)[:, None]
    assert pooled_outputs.shape == (B, D)
    return pooled_outputs


def max_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    B, _S, D = hidden_states.shape
    unmasked_outputs = hidden_states * attention_mask[..., None]
    pooled_outputs = unmasked_outputs.max(dim=1).values
    assert pooled_outputs.shape == (B, D)
    return pooled_outputs


def stack_pool(
    hidden_states: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    B, S, D = hidden_states.shape
    unmasked_outputs = hidden_states * attention_mask[..., None]
    pooled_outputs = unmasked_outputs.reshape((B, S * D))  # stack along seq length
    assert pooled_outputs.shape == (B, S * D)
    return pooled_outputs


def load_embedder_and_tokenizer(name: str, torch_dtype: str = "float32", **kwargs):
    """Load a T5 embedder (encoder) and its tokenizer.

    Supported names:
      - ``"gtr_base"`` / ``"t5-base"``: pretrained encoder of
        ``sentence-transformers/gtr-t5-base``.
      - ``"gtr_base__random_init"``: same architecture, randomly initialized.
      - Any other Hugging Face model id / path whose config is a T5 config
        (e.g. ``"t5-base"`` itself) is loaded via ``AutoModel`` and its
        ``.encoder`` is used when available.
    """
    model_kwargs = {
        "low_cpu_mem_usage": True,  # Not compatible with DeepSpeed
        "output_hidden_states": False,
    }

    if name in ("gtr_base", "t5-base"):
        # `device_map="cpu"` explicitly: when this is called from inside another
        # model's `from_pretrained` (meta-device init context in
        # transformers >= 5), a bare `from_pretrained` would inherit the meta
        # default device and raise. Pinning the device map avoids that; the outer
        # loader then copies the checkpoint weights into these submodules.
        model = transformers.AutoModel.from_pretrained(
            "sentence-transformers/gtr-t5-base", device_map="cpu", **model_kwargs
        ).encoder
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "sentence-transformers/gtr-t5-base"
        )
    elif name == "gtr_base__random_init":
        config = transformers.AutoConfig.from_pretrained(
            "sentence-transformers/gtr-t5-base"
        )
        model = transformers.AutoModel.from_config(config).encoder
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "sentence-transformers/gtr-t5-base"
        )
    else:
        # Generic fallback: only T5 architectures are supported.
        config = transformers.AutoConfig.from_pretrained(name)
        if getattr(config, "model_type", None) != "t5":
            raise ValueError(
                f"Unsupported embedder {name!r}: this codebase is restricted to "
                f"T5 embedders (got model_type={getattr(config, 'model_type', None)!r}). "
                f"Supported names: {EMBEDDER_MODEL_NAMES}"
            )
        auto_model = transformers.AutoModel.from_pretrained(
            name, device_map="cpu", **model_kwargs
        )
        model = auto_model.encoder if hasattr(auto_model, "encoder") else auto_model
        tokenizer = transformers.AutoTokenizer.from_pretrained(name)

    return model, tokenizer


def load_encoder_decoder(
    model_name: str, lora: bool = False
) -> transformers.AutoModelForSeq2SeqLM:
    model_kwargs: dict[str, Any] = {
        "low_cpu_mem_usage": True,
    }
    if lora:
        model_kwargs.update(
            {
                "load_in_8bit": True,
                "device_map": "auto",
            }
        )
    # See note in `load_embedder_and_tokenizer`: pin device so nested loads
    # work inside an outer `from_pretrained` meta-device context.
    model_kwargs.setdefault("device_map", "cpu")
    return transformers.AutoModelForSeq2SeqLM.from_pretrained(
        model_name, **model_kwargs
    )


def load_tokenizer(name: str, max_length: int) -> transformers.PreTrainedTokenizer:
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        name,
        padding="max_length",
        truncation="max_length",
        max_length=max_length,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Disable super annoying warning:
    # https://github.com/huggingface/transformers/issues/22638
    tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True
    return tokenizer
