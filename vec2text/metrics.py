"""Cosine-similarity metric between original and reconstructed strings.

Uses the T5 encoder of ``sentence-transformers/gtr-t5-base`` (the same
embedder used for inversion) with mean pooling. The model/tokenizer are
loaded lazily once and cached for subsequent calls.
"""

import scipy.stats
import torch

from vec2text_minimal.vec2text.models.model_utils import mean_pool

_EMBEDDER_NAME = "sentence-transformers/gtr-t5-base"
_cached_tokenizer = None
_cached_model = None


def _load_embedder():
    global _cached_tokenizer, _cached_model
    if _cached_model is None:
        from transformers import AutoModel, AutoTokenizer

        _cached_tokenizer = AutoTokenizer.from_pretrained(_EMBEDDER_NAME)
        _cached_model = AutoModel.from_pretrained(_EMBEDDER_NAME).encoder
        _cached_model.eval()
    return _cached_tokenizer, _cached_model


def _embed(texts: list[str]) -> torch.Tensor:
    tokenizer, model = _load_embedder()
    device = next(model.parameters()).device
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        return_tensors="pt",
        max_length=128,
    ).to(device)
    with torch.no_grad():
        outputs = model(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
        )
        embeddings = mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
    return embeddings


class EmbeddingCosineSimilarity:
    """Computes the cosine similarity between two lists of
    string pairs using T5 embeddings.
    """

    def __call__(self, s1: list[str], s2: list[str]) -> dict[str, float]:
        if not s1 or not s2:
            return {
                "emb_cos_sim_mean": 0.0,
                "emb_cos_sim_sem": 0.0,
            }
        try:
            e1 = _embed(s1)
            e2 = _embed(s2)
            sims = torch.nn.functional.cosine_similarity(e1, e2, dim=1)
            return {
                "emb_cos_sim_mean": sims.mean().item(),
                "emb_cos_sim_sem": float(scipy.stats.sem(sims.cpu().numpy())),
            }
        except Exception:
            print("Error computing embeddings. Returning zeros.")
            return {
                "emb_cos_sim_mean": 0.0,
                "emb_cos_sim_sem": 0.0,
            }
            raise
