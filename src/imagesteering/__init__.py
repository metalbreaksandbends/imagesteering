import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol
from PIL import Image
import torch
from torch import Tensor, nn
from torchvision.utils import save_image
from transformers import (
    AutoModelForMultimodalLM,
    AutoProcessor,
    BatchFeature,
    PreTrainedModel,
)


class MultimodalProcessor(Protocol):
    def apply_chat_template(
        self,
        conversation: list[dict[str, object]],
        *,
        add_generation_prompt: bool = False,
        tokenize: bool = False,
    ) -> str: ...

    def __call__(
        self,
        *,
        text: str,
        images: list[Tensor],
        return_tensors: str,
    ) -> BatchFeature: ...


MODEL_NAME = "Qwen/Qwen3.5-0.8B"
DATASET = [
    ("Hello", "Hello there!"), #(User prompt, response)
]


def _infer_image_size(
    model: PreTrainedModel,
    processor: MultimodalProcessor,
) -> tuple[int, int]:
    vision_config = getattr(getattr(model, "config", None), "vision_config", None)
    configured_size = getattr(vision_config, "image_size", None)
    if isinstance(configured_size, int):
        return configured_size, configured_size
    if (
        isinstance(configured_size, (tuple, list))
        and len(configured_size) == 2
        and all(isinstance(dimension, int) for dimension in configured_size)
    ):
        return configured_size[0], configured_size[1]

    image_processor = getattr(processor, "image_processor", None)
    size = getattr(image_processor, "size", None)
    height = getattr(size, "height", None)
    width = getattr(size, "width", None)
    if isinstance(height, int) and isinstance(width, int):
        return height, width

    patch_size = getattr(
        image_processor,
        "patch_size",
        getattr(vision_config, "patch_size", None),
    )
    merge_size = getattr(
        image_processor,
        "merge_size",
        getattr(vision_config, "spatial_merge_size", 1),
    )
    min_pixels = getattr(image_processor, "min_pixels", None)
    if min_pixels is None:
        min_pixels = getattr(size, "min_pixels", None)
    if min_pixels is None:
        min_pixels = getattr(size, "shortest_edge", None)
    if (
        isinstance(patch_size, int)
        and isinstance(merge_size, int)
        and isinstance(min_pixels, int)
        and patch_size > 0
        and merge_size > 0
        and min_pixels > 0
    ):
        alignment = patch_size * merge_size
        dimension = (
            int((min_pixels**0.5 + alignment - 1) // alignment) * alignment
        )
        return dimension, dimension

    raise ValueError(
        "Could not infer image dimensions from the model or image processor. "
        "Specify image_size explicitly."
    )


def _total_variation(image: Tensor) -> Tensor:
    differences = []
    if image.shape[-1] > 1:
        differences.append((image[..., 1:] - image[..., :-1]).abs().mean())
    if image.shape[-2] > 1:
        differences.append((image[..., 1:, :] - image[..., :-1, :]).abs().mean())
    if not differences:
        return image.new_zeros(())
    return torch.stack(differences).mean()


def optimize_image(
    model: PreTrainedModel,
    processor: MultimodalProcessor,
    examples: Sequence[tuple[str, str]],
    *,
    steps: int = 500,
    learning_rate: float = 0.05,
    image_size: int | tuple[int, int] | None = None,
    smoothness_weight: float = 0.1,
) -> Tensor:
    """Optimize one RGB image to make the model produce each target response."""
    if not examples:
        raise ValueError("At least one input/output example is required.")
    if steps < 1:
        raise ValueError("steps must be greater than zero.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than zero.")
    if smoothness_weight < 0:
        raise ValueError("smoothness_weight must not be negative.")
    if image_size is None:
        image_height, image_width = _infer_image_size(model, processor)
    elif isinstance(image_size, int):
        image_height = image_width = image_size
    else:
        if len(image_size) != 2:
            raise ValueError("image_size must be an integer or (height, width).")
        image_height, image_width = image_size
    if image_height < 1 or image_width < 1:
        raise ValueError("Image dimensions must be greater than zero.")

    for prompt, response in examples:
        if not prompt.strip() or not response.strip():
            raise ValueError("Each example must have a non-empty input and response.")

    device = next(model.parameters()).device
    image_logits = nn.Parameter(
        torch.randn(3, image_height, image_width, device=device)
    )
    optimizer = torch.optim.Adam([image_logits], lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=steps,
        eta_min=learning_rate * 0.1,
    )
    was_training = model.training
    parameters = list(model.parameters())
    requires_grad = [parameter.requires_grad for parameter in parameters]
    model.eval()
    for parameter in parameters:
        parameter.requires_grad_(False)

    try:
        prepared_examples = []
        initial_image = image_logits.detach().sigmoid() * 255.0
        for prompt, response in examples:
            user_message = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            prompt_text = processor.apply_chat_template(
                user_message,
                add_generation_prompt=True,
                tokenize=False,
            )
            full_text = processor.apply_chat_template(
                user_message + [{"role": "assistant", "content": response}],
                tokenize=False,
            )
            prompt_inputs = processor(
                text=prompt_text,
                images=[initial_image],
                return_tensors="pt",
            )
            prefix_ids = prompt_inputs["input_ids"].to(device)
            prepared_examples.append((full_text, prefix_ids))
        print("training!!!")
        for i in range(steps):
            step_learning_rate = optimizer.param_groups[0]["lr"]
            optimizer.zero_grad()
            image = image_logits.sigmoid() * 255.0
            losses = []

            for full_text, prefix_ids in prepared_examples:
                inputs = processor(
                    text=full_text,
                    images=[image],
                    return_tensors="pt",
                )
                inputs = inputs.to(device)
                input_ids = inputs["input_ids"]

                prefix_length = prefix_ids.shape[-1]
                if input_ids.shape[-1] <= prefix_length or not torch.equal(
                    input_ids[:, :prefix_length], prefix_ids
                ):
                    raise ValueError(
                        "The processor's prompt tokens do not match the start of the "
                        "input/response tokens; check the model's chat template."
                    )

                labels = input_ids.clone()
                labels[:, :prefix_length] = -100
                outputs = model(**inputs, labels=labels, use_cache=False)
                loss = outputs.loss
                if loss is None:
                    raise RuntimeError("The model did not return a training loss.")
                losses.append(loss)

            response_loss = torch.stack(losses).mean()
            smoothness_loss = _total_variation(image)
            total_loss = response_loss + smoothness_weight * smoothness_loss
            if not total_loss.requires_grad:
                raise RuntimeError(
                    "Gradients did not reach the image. The model's image processor "
                    "may not support differentiable tensor inputs."
                )
            total_loss.backward()
            if image_logits.grad is None:
                raise RuntimeError(
                    "Gradients did not reach the image. The model's image processor "
                    "may not support differentiable tensor inputs."
                )
            optimizer.step()
            scheduler.step()
            print(
                f"Step {i + 1}/{steps} - response loss: {response_loss.item():.4f} "
                f"- smoothness: {smoothness_loss.item():.4f} "
                f"- lr: {step_learning_rate:.6g}",
                flush=True,
            )

        return image_logits.detach().sigmoid()
    finally:
        for parameter, requires_grad_before in zip(parameters, requires_grad):
            parameter.requires_grad_(requires_grad_before)
        model.train(was_training)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optimize an image to steer a multimodal model toward target responses."
    )
    parser.add_argument("--model", default=MODEL_NAME, help="Hugging Face model ID.")
    parser.add_argument("--output", type=Path, default=Path("optimized.png"))
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.06)
    parser.add_argument(
        "--smoothness-weight",
        type=float,
        default=0.35,
        help="Weight for the image total-variation penalty; use 0 to disable.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        help="Override the model-inferred square image dimensions.",
    )
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model,
        device_map="auto",
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    image = optimize_image(
        model,
        processor,
        DATASET,
        steps=args.steps,
        learning_rate=args.learning_rate,
        image_size=args.image_size,
        smoothness_weight=args.smoothness_weight,
    )
    save_image(image.cpu(), args.output)
    print(f"Saved optimized image to {args.output}")


if __name__ == "__main__":
    main()
