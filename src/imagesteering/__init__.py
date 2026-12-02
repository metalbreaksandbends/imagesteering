import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol
from PIL import Image
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.transforms.functional import to_tensor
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
DATASET = []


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


def _prepare_starting_image(
    image: Tensor,
    image_size: tuple[int, int],
    device: torch.device,
) -> Tensor:
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("The starting image must have shape (3, height, width).")
    if image.shape[1] < 1 or image.shape[2] < 1:
        raise ValueError("The starting image dimensions must be greater than zero.")
    image = image.detach().to(device=device, dtype=torch.float32)
    if not torch.isfinite(image).all():
        raise ValueError("The starting image must contain only finite pixel values.")
    if torch.any((image < 0) | (image > 1)):
        raise ValueError("The starting image pixel values must be between 0 and 1.")
    if image.shape[-2:] != image_size:
        image = F.interpolate(
            image.unsqueeze(0),
            size=image_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    return image


def _image_similarity(image: Tensor, reference: Tensor) -> Tensor:
    """Return one minus the normalized root-mean-square pixel difference."""
    return 1.0 - (image - reference).square().mean().sqrt()


def optimize_image(
    model: PreTrainedModel,
    processor: MultimodalProcessor,
    examples: Sequence[tuple[str, str]],
    *,
    steps: int = 500,
    learning_rate: float = 0.05,
    image_size: int | tuple[int, int] | None = None,
    smoothness_weight: float = 0.1,
    starting_image: Tensor | None = None,
    similarity_weight: float = 1.0,
    data_frequency: int = 15,
    checkpoint_rate: int = 0
) -> Tensor:
    """Optimize an RGB image for target responses, optionally preserving a start image.

    ``starting_image``, when provided, must be an RGB tensor in the [0, 1] range.
    """
    if not examples:
        raise ValueError("At least one input/output example is required.")
    if steps < 1:
        raise ValueError("steps must be greater than zero.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than zero.")
    if smoothness_weight < 0:
        raise ValueError("smoothness_weight must not be negative.")
    if similarity_weight < 0:
        raise ValueError("similarity_weight must not be negative.")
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
    reference_image = None
    if starting_image is None:
        initial_logits = torch.randn(3, image_height, image_width, device=device)
    else:
        reference_image = _prepare_starting_image(
            starting_image,
            (image_height, image_width),
            device,
        )
        initial_logits = torch.logit(reference_image.clamp(1e-6, 1 - 1e-6))
    image_logits = nn.Parameter(initial_logits)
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
        prepared_examples: list[
            tuple[str, Tensor, BatchFeature | None, BatchFeature | None]
        ] = []
        image_processor = getattr(processor, "image_processor", None)
        image_input_names = set(getattr(image_processor, "model_input_names", ()))
        can_process_images_separately = callable(image_processor) and bool(
            image_input_names
        )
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
            static_inputs = None
            static_image_metadata = None
            if can_process_images_separately:
                full_inputs = processor(
                    text=full_text,
                    images=[initial_image],
                    return_tensors="pt",
                )
                input_ids = full_inputs["input_ids"].to(device)
                prefix_length = prefix_ids.shape[-1]
                if input_ids.shape[-1] <= prefix_length or not torch.equal(
                    input_ids[:, :prefix_length], prefix_ids
                ):
                    raise ValueError(
                        "The processor's prompt tokens do not match the start of the "
                        "input/response tokens; check the model's chat template."
                    )

                if image_input_names.intersection(full_inputs):
                    static_inputs = BatchFeature(
                        data={
                            name: value
                            for name, value in full_inputs.items()
                            if name not in image_input_names
                        }
                    ).to(device)
                    grid_inputs = {
                        name: value
                        for name, value in full_inputs.items()
                        if name in image_input_names and name.endswith("_grid_thw")
                    }
                    if grid_inputs:
                        static_image_metadata = BatchFeature(
                            data=grid_inputs
                        ).to(device)
            prepared_examples.append(
                (full_text, prefix_ids, static_inputs, static_image_metadata)
            )
        print("training!!!")
        for i in range(steps):
            step_learning_rate = optimizer.param_groups[0]["lr"]
            optimizer.zero_grad()
            normalized_image = image_logits.sigmoid()
            image = normalized_image * 255.0
            losses = []

            for (
                full_text,
                prefix_ids,
                static_inputs,
                static_image_metadata,
            ) in prepared_examples:
                if static_inputs is not None:
                    image_inputs = image_processor(
                        images=[image],
                        return_tensors="pt",
                        device=device,
                    )
                    if static_image_metadata is not None:
                        image_inputs.update(static_image_metadata)
                    inputs = BatchFeature(
                        data={**static_inputs, **image_inputs}
                    ).to(device)
                else:
                    inputs = processor(
                        text=full_text,
                        images=[image],
                        return_tensors="pt",
                    ).to(device)
                input_ids = inputs["input_ids"]

                prefix_length = prefix_ids.shape[-1]
                if static_inputs is None and (
                    input_ids.shape[-1] <= prefix_length
                    or not torch.equal(
                        input_ids[:, :prefix_length], prefix_ids
                    )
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
            similarity_score = None
            if reference_image is not None:
                similarity_loss = (
                    normalized_image - reference_image
                ).square().mean()
                similarity_score = _image_similarity(
                    normalized_image,
                    reference_image,
                )
                total_loss = total_loss + similarity_weight * similarity_loss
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
            progress = (
                f"Step {i + 1}/{steps}")
            if (((i+1) % data_frequency) == 0) or (checkpoint_rate !=0 and (((i+1) % checkpoint_rate) == 0)):
                progress += f" - response loss: {response_loss.item():.4f} "
                progress += f"- smoothness: {smoothness_loss.item():.4f} "
                if similarity_score is not None:
                    progress += f"- similarity: {similarity_score.item() * 100:.2f}% "
                progress += f"- lr: {step_learning_rate:.6g}" #idk where this value is, so just to be safe.
            print(
                progress, 
                flush=True,
            )
            if checkpoint_rate != 0:
                if ((i+1) % checkpoint_rate) == 0:
                    print("Checkpoint saved!",f"out/checkpoint_{i+1}.png")
                    save_image(image_logits.detach().sigmoid(),f"out/checkpoint_{i+1}.png")

        optimized_image = image_logits.detach().sigmoid()
        if reference_image is not None:
            similarity = _image_similarity(optimized_image, reference_image)
            print(
                "Final similarity to starting image: "
                f"{similarity.item() * 100:.2f}%",
                flush=True,
            )
        return optimized_image
    finally:
        for parameter, requires_grad_before in zip(parameters, requires_grad):
            parameter.requires_grad_(requires_grad_before)
        model.train(was_training)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optimize an image to steer a multimodal model toward target responses."
    )
    parser.add_argument("--model", default=MODEL_NAME, help="Hugging Face model ID.")
    parser.add_argument("--output", type=Path, default=Path("out/optimized.png"))
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.06)
    parser.add_argument(
        "--smoothness-weight",
        type=float,
        default=0.35,
        help="Weight for the image total-variation penalty; use 0 to disable.",
    )
    parser.add_argument(
        "--initial-image",
        type=Path,
        help="RGB image to use as the optimization starting point.",
    )
    parser.add_argument(
        "--similarity-weight",
        type=float,
        default=1.0,
        help="Weight for preserving the initial image; use 0 to disable.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        help="Override the model-inferred square image dimensions.",
    )
    parser.add_argument(
        "--data-frequency",
        type=int,
        default=15,
        help="How often to print loss and other training information."
        )
    parser.add_argument(
        "--checkpoint-rate",
        type=int,
        default=0,
        help="how often to output a checkpoint of the in progress image."
    )
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model,
        device_map="auto",
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    starting_image = None
    if args.initial_image is not None:
        with Image.open(args.initial_image) as image_file:
            starting_image = to_tensor(image_file.convert("RGB"))
    image = optimize_image(
        model,
        processor,
        DATASET,
        steps=args.steps,
        learning_rate=args.learning_rate,
        image_size=args.image_size,
        smoothness_weight=args.smoothness_weight,
        starting_image=starting_image,
        similarity_weight=args.similarity_weight,
        data_frequency=args.data_frequency,
        checkpoint_rate=args.checkpoint_rate
    )
    save_image(image.cpu(), args.output)
    print(f"Saved optimized image to {args.output}")


if __name__ == "__main__":
    main()
