import copy

import torch
import transformers

from vec2text_minimal import vec2text
from vec2text_minimal.vec2text.models.model_utils import device

SUPPORTED_MODELS = ["gtr-base", "t5-base"]


def load_pretrained_corrector(embedder: str) -> vec2text.trainers.Corrector:
    """Gets the Corrector object for the given embedder.

    Only T5-based embedders are supported. Both ``"gtr-base"`` and
    ``"t5-base"`` refer to the pretrained GTR-T5-base inverter checkpoints
    (``sentence-transformers/gtr-t5-base`` encoder embeddings decoded with a
    ``t5-base`` encoder-decoder).
    """
    assert embedder in SUPPORTED_MODELS, (
        f"embedder to invert `{embedder}` not in list of supported models: {SUPPORTED_MODELS}"
    )

    inversion_model = vec2text.models.InversionModel.from_pretrained("jxm/gtr__nq__32")
    model = vec2text.models.CorrectorEncoderModel.from_pretrained(
        "jxm/gtr__nq__32__correct"
    )

    return load_corrector(inversion_model, model)


def load_corrector(
    inversion_model: vec2text.models.InversionModel,
    corrector_model: vec2text.models.CorrectorEncoderModel,
) -> vec2text.trainers.Corrector:
    """Load in the inversion and corrector models

    Args:
        inversion_model (vec2text.models.InversionModel): _description_
        corrector_model (vec2text.models.CorrectorEncoderModel): _description_

    Returns:
        vec2text.trainers.Corrector: Corrector model to invert an embedding back to text
    """

    inversion_trainer = vec2text.trainers.InversionTrainer(
        model=inversion_model,
        train_dataset=None,
        eval_dataset=None,
        data_collator=transformers.DataCollatorForSeq2Seq(
            inversion_model.tokenizer,
            label_pad_token_id=-100,
        ),
    )

    # backwards compatibility stuff
    corrector_model.config.dispatch_batches = None
    corrector = vec2text.trainers.Corrector(
        model=corrector_model,
        inversion_trainer=inversion_trainer,
        args=None,
        data_collator=vec2text.collator.DataCollatorForCorrection(
            tokenizer=inversion_trainer.model.tokenizer
        ),
    )
    return corrector


def invert_embeddings(
    embeddings: torch.Tensor,
    corrector: vec2text.trainers.Corrector,
    num_steps: int | None = None,
    sequence_beam_width: int = 0,
) -> list[str]:
    corrector.inversion_trainer.model.eval()
    corrector.model.eval()

    gen_kwargs = copy.copy(corrector.gen_kwargs)
    gen_kwargs["min_length"] = 1
    gen_kwargs["max_length"] = 128

    if num_steps is None:
        assert sequence_beam_width == 0, (
            "can't set a nonzero beam width without multiple steps"
        )

        regenerated = corrector.inversion_trainer.generate(
            inputs={
                "frozen_embeddings": embeddings,
            },
            generation_kwargs=gen_kwargs,
        )
    else:
        corrector.return_best_hypothesis = sequence_beam_width > 0
        regenerated = corrector.generate(
            inputs={
                "frozen_embeddings": embeddings,
            },
            generation_kwargs=gen_kwargs,
            num_recursive_steps=num_steps,
            sequence_beam_width=sequence_beam_width,
        )

    output_strings = corrector.tokenizer.batch_decode(
        regenerated, skip_special_tokens=True
    )
    return output_strings


def invert_embeddings_and_return_hypotheses(
    embeddings: torch.Tensor,
    corrector: vec2text.trainers.Corrector,
    num_steps: int | None = None,
    sequence_beam_width: int = 0,
) -> list[str]:
    corrector.inversion_trainer.model.eval()
    corrector.model.eval()

    gen_kwargs = copy.copy(corrector.gen_kwargs)
    gen_kwargs["min_length"] = 1
    gen_kwargs["max_length"] = 128

    corrector.return_best_hypothesis = sequence_beam_width > 0

    regenerated, hypotheses = corrector.generate_with_hypotheses(
        inputs={
            "frozen_embeddings": embeddings,
        },
        generation_kwargs=gen_kwargs,
        num_recursive_steps=num_steps,
        sequence_beam_width=sequence_beam_width,
    )

    output_strings = []
    for hypothesis in regenerated:
        output_strings.append(
            corrector.tokenizer.batch_decode(hypothesis, skip_special_tokens=True)
        )

    return output_strings, hypotheses


def invert_strings(
    strings: list[str],
    corrector: vec2text.trainers.Corrector,
    num_steps: int | None = None,
    sequence_beam_width: int = 0,
) -> list[str]:
    inputs = corrector.embedder_tokenizer(
        strings,
        return_tensors="pt",
        max_length=128,
        truncation=True,
        padding="max_length",
    )
    inputs = inputs.to(device)
    with torch.no_grad():
        frozen_embeddings = corrector.inversion_trainer.call_embedding_model(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
        )
    return invert_embeddings(
        embeddings=frozen_embeddings,
        corrector=corrector,
        num_steps=num_steps,
        sequence_beam_width=sequence_beam_width,
    )
