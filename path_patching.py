from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from functools import wraps
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

import torch
from torch import Tensor
from transformers import PreTrainedModel
from transformers.models.llama import modeling_llama as llama_modeling
from line_profiler import profile

from explaination import (
    _get_pre_hook_tensor,
    _restore_pre_hook_input_structure,
    get_decoder_layers,
    make_token_position_perturbed_inputs_embeds,
    make_token_position_replaced_input_ids,
)


HeadReceiverKind = Literal["q", "k"]
PerturbationMode = Literal["noise", "replace"]


@dataclass(frozen=True)
class AttentionHeadPatchSpec:
    layer_idx: int
    head_idx: int
    receiver: HeadReceiverKind


def _clone_detached(tensor: Tensor) -> Tensor:
    return tensor.detach().clone()


def _group_neurons_by_layer(neurons_to_patch: Optional[List[Tuple[int, int]]]) -> Dict[int, List[int]]:
    neurons_by_layer: Dict[int, List[int]] = defaultdict(list)
    if neurons_to_patch is None:
        return neurons_by_layer
    for layer_idx, neuron_idx in neurons_to_patch:
        neurons_by_layer[int(layer_idx)].append(int(neuron_idx))
    return neurons_by_layer


def _group_head_specs_by_layer(
    head_patch_specs: Optional[List[AttentionHeadPatchSpec]],
) -> Dict[int, List[AttentionHeadPatchSpec]]:
    specs_by_layer: Dict[int, List[AttentionHeadPatchSpec]] = defaultdict(list)
    if head_patch_specs is None:
        return specs_by_layer
    for spec in head_patch_specs:
        specs_by_layer[int(spec.layer_idx)].append(spec)
    return specs_by_layer


def _validate_head_patch_specs(attn_module, specs: Iterable[AttentionHeadPatchSpec]) -> None:
    receiver_by_head: Dict[int, HeadReceiverKind] = {}
    k_receiver_by_kv_head: Dict[int, bool] = {}
    q_receiver_by_kv_head: Dict[int, bool] = {}
    for spec in specs:
        if spec.head_idx < 0 or spec.head_idx >= attn_module.config.num_attention_heads:
            raise ValueError(
                f"head_idx {spec.head_idx} is out of range for layer {spec.layer_idx} "
                f"(num_attention_heads={attn_module.config.num_attention_heads})"
            )
        existing = receiver_by_head.get(spec.head_idx)
        if existing is not None and existing != spec.receiver:
            raise ValueError(
                f"Conflicting receiver settings for layer {spec.layer_idx}, head {spec.head_idx}: "
                f"{existing!r} vs {spec.receiver!r}"
            )
        receiver_by_head[spec.head_idx] = spec.receiver

        kv_head_idx = spec.head_idx // attn_module.num_key_value_groups
        if spec.receiver == "k":
            q_receiver_by_kv_head[kv_head_idx] = True
        else:
            k_receiver_by_kv_head[kv_head_idx] = True

    conflicts = sorted(set(k_receiver_by_kv_head).intersection(q_receiver_by_kv_head))
    if conflicts:
        raise ValueError(
            f"Layer {attn_module.layer_idx} has incompatible head patch specs that share kv head(s) {conflicts}. "
            "A shared kv head cannot be both kept corrupted and restored clean in the same run."
        )


def _patch_attention_forward_inputs(
    layer_idx: int,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    clean_cache: Dict[str, Dict[int, Tensor]],
    head_patch_specs_by_layer: Dict[int, List[AttentionHeadPatchSpec]],
):
    if layer_idx not in head_patch_specs_by_layer:
        return query, key, value

    specs = head_patch_specs_by_layer[layer_idx]
    query_patched = query.clone()
    key_patched = key.clone()
    value_patched = value.clone()
    clean_query = clean_cache["post_rope_q"][layer_idx].to(query.device, query.dtype)
    clean_key = clean_cache["post_rope_k"][layer_idx].to(key.device, key.dtype)
    clean_value = clean_cache["post_rope_v"][layer_idx].to(value.device, value.dtype)

    q_heads_to_clean = []
    kv_heads_to_clean_for_k = []
    kv_heads_to_clean_for_v = []
    for spec in specs:
        kv_head_idx = spec.head_idx // (query.shape[1] // key.shape[1])
        if spec.receiver == "q":
            kv_heads_to_clean_for_k.append(kv_head_idx)
            kv_heads_to_clean_for_v.append(kv_head_idx)
        else:
            q_heads_to_clean.append(spec.head_idx)
            kv_heads_to_clean_for_v.append(kv_head_idx)

    if q_heads_to_clean:
        query_patched[:, q_heads_to_clean] = clean_query[:, q_heads_to_clean]
    if kv_heads_to_clean_for_k:
        key_patched[:, kv_heads_to_clean_for_k] = clean_key[:, kv_heads_to_clean_for_k]
    if kv_heads_to_clean_for_v:
        value_patched[:, kv_heads_to_clean_for_v] = clean_value[:, kv_heads_to_clean_for_v]
    return query_patched, key_patched, value_patched


def _restore_attn_output_structure(clean_output: Tensor, original_output):
    if isinstance(original_output, tuple):
        return (clean_output,) + original_output[1:]
    return clean_output


def _compute_attention_outputs_and_scores(
    module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Optional[Tensor],
    scaling: float,
    dropout: float,
):
    key_states = llama_modeling.repeat_kv(key, module.num_key_value_groups)
    value_states = llama_modeling.repeat_kv(value, module.num_key_value_groups)

    attn_scores = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    masked_scores = attn_scores
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        masked_scores = masked_scores + causal_mask

    attn_probs = torch.nn.functional.softmax(masked_scores, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_probs = torch.nn.functional.dropout(attn_probs, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_probs, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_scores, masked_scores, attn_probs


def _compute_mlp_activation_deltas(
    clean_mlp_intermediates: Dict[int, Tensor],
    corrupted_mlp_intermediates: Dict[int, Tensor],
) -> Dict[int, Tensor]:
    """
    Args:
        clean_mlp_intermediates:
            Dict[layer_idx, Tensor[batch_size, seq_len, intermediate_size]]
        corrupted_mlp_intermediates:
            Dict[layer_idx, Tensor[batch_size, seq_len, intermediate_size]]
    Returns:
        Dict[layer_idx, Tensor[batch_size, seq_len, intermediate_size]]
    """
    if set(clean_mlp_intermediates) != set(corrupted_mlp_intermediates):
        raise ValueError("clean and corrupted MLP caches must contain the same layers")

    mlp_activation_deltas: Dict[int, Tensor] = {}
    for layer_idx in sorted(clean_mlp_intermediates):
        clean_layer = clean_mlp_intermediates[layer_idx]  # Tensor[batch_size, seq_len, intermediate_size]
        corrupted_layer = corrupted_mlp_intermediates[layer_idx]  # Tensor[batch_size, seq_len, intermediate_size]
        mlp_activation_deltas[layer_idx] = _clone_detached(
            corrupted_layer - clean_layer  # Tensor[batch_size, seq_len, intermediate_size]
        )
    return mlp_activation_deltas


def _select_topk_neurons_by_delta(
    mlp_activation_deltas: Dict[int, Tensor],
    top_k: int,
) -> List[Tuple[int, int]]:
    """
    Args:
        mlp_activation_deltas:
            Dict[layer_idx, Tensor[batch_size, seq_len, intermediate_size]]
        top_k:
            Number of neurons to select globally across all layers.
    Returns:
        List[(layer_idx, neuron_idx)]
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    if not mlp_activation_deltas:
        return []

    layer_indices = sorted(mlp_activation_deltas)
    per_layer_scores = []
    for layer_idx in layer_indices:
        layer_delta = mlp_activation_deltas[layer_idx]  # Tensor[batch_size, seq_len, intermediate_size]
        reduce_dims = tuple(range(layer_delta.ndim - 1))
        layer_score = (
            layer_delta.abs().mean(dim=reduce_dims) if reduce_dims else layer_delta.abs()
        )  # Tensor[intermediate_size]
        per_layer_scores.append(layer_score)

    stacked_scores = torch.stack(per_layer_scores, dim=0)  # Tensor[num_layers, intermediate_size]
    flat_scores = stacked_scores.reshape(-1)  # Tensor[num_layers * intermediate_size]
    actual_top_k = min(top_k, flat_scores.numel())
    topk_indices = torch.topk(flat_scores, k=actual_top_k, largest=True).indices

    neurons_to_patch = []
    intermediate_size = stacked_scores.shape[-1]
    for flat_idx in topk_indices.tolist():
        layer_offset = flat_idx // intermediate_size
        neuron_idx = flat_idx % intermediate_size
        neurons_to_patch.append((layer_indices[layer_offset], neuron_idx))
    return neurons_to_patch


def _kl_divergence_from_probs(
    clean_probs: Tensor,
    patched_probs: Tensor,
    eps: float = 1e-12,
) -> Tensor:
    clean_probs = clean_probs.clamp_min(eps)
    patched_probs = patched_probs.clamp_min(eps)
    return (clean_probs * (clean_probs.log() - patched_probs.log())).sum(dim=-1)


def _average_receiver_head_kl(
    clean_cache: Dict[str, Dict[int, Tensor]],
    patched_cache: Dict[str, Dict[int, Tensor]],
    head_patch_specs: List[AttentionHeadPatchSpec],
) -> Tuple[float, Dict[Tuple[int, int, str], Tensor]]:
    if not head_patch_specs:
        return 0.0, {}
    per_head_kl: Dict[Tuple[int, int, str], Tensor] = {}
    avg_kl = 0.0
    for spec in head_patch_specs:
        clean_probs = clean_cache["attn_probs"][spec.layer_idx][:, spec.head_idx]
        patched_probs = patched_cache["attn_probs"][spec.layer_idx][:, spec.head_idx]
        head_kl = _kl_divergence_from_probs(clean_probs=clean_probs, patched_probs=patched_probs)
        per_head_kl[(spec.layer_idx, spec.head_idx, spec.receiver)] = _clone_detached(head_kl)
        avg_kl += head_kl.mean().item()
    return avg_kl / len(head_patch_specs), per_head_kl

@profile
def run_decoder_forward_with_path_patching(
    model: PreTrainedModel,
    attention_mask: Tensor,
    input_ids: Optional[Tensor] = None,
    inputs_embeds: Optional[Tensor] = None,
    *,
    clean_cache_to_restore: Optional[Dict[str, Dict[int, Tensor]]] = None,
    corrupted_mlp_cache: Optional[Dict[int, Tensor]] = None,
    neurons_to_patch: Optional[List[Tuple[int, int]]] = None,
    head_patch_specs: Optional[List[AttentionHeadPatchSpec]] = None,
    cache_clean_run: bool = False,
    cache_corrupted_mlp_run: bool = False,
) -> Dict[str, Any]:
    layers = get_decoder_layers(model)
    neurons_by_layer = _group_neurons_by_layer(neurons_to_patch)
    head_patch_specs_by_layer = _group_head_specs_by_layer(head_patch_specs)

    clean_cache: Dict[str, Dict[int, Tensor]] = {
        "attn_outputs": {},
        "mlp_outputs": {},
        "mlp_intermediates": {},
        "q_proj": {},
        "k_proj": {},
        "v_proj": {},
        "post_rope_q": {},
        "post_rope_k": {},
        "post_rope_v": {},
        "attn_scores": {},
        "attn_masked_scores": {},
        "attn_probs": {},
    }
    observed_cache: Dict[str, Dict[int, Tensor]] = {
        "attn_outputs": {},
        "mlp_outputs": {},
        "mlp_intermediates": {},
        "q_proj": {},
        "k_proj": {},
        "v_proj": {},
        "post_rope_q": {},
        "post_rope_k": {},
        "post_rope_v": {},
        "attn_scores": {},
        "attn_masked_scores": {},
        "attn_probs": {},
    }

    with ExitStack() as stack:
        original_attn_impl = getattr(model.config, "_attn_implementation", None)
        if original_attn_impl is not None:
            model.config._attn_implementation = "eager"
            stack.callback(lambda: setattr(model.config, "_attn_implementation", original_attn_impl))

        original_eager_attention_forward = llama_modeling.eager_attention_forward

        @wraps(original_eager_attention_forward)
        def wrapped_eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=0.0,
            **kwargs,
        ):
            layer_idx = module.layer_idx
            if clean_cache_to_restore is not None and layer_idx in head_patch_specs_by_layer:
                query, key, value = _patch_attention_forward_inputs(
                    layer_idx=layer_idx,
                    query=query,
                    key=key,
                    value=value,
                    clean_cache=clean_cache_to_restore,
                    head_patch_specs_by_layer=head_patch_specs_by_layer,
                )

            attn_output, attn_scores, masked_scores, attn_probs = _compute_attention_outputs_and_scores(
                module=module,
                query=query,
                key=key,
                value=value,
                attention_mask=attention_mask,
                scaling=scaling,
                dropout=dropout,
            )
            observed_cache["post_rope_q"][layer_idx] = _clone_detached(query)
            observed_cache["post_rope_k"][layer_idx] = _clone_detached(key)
            observed_cache["post_rope_v"][layer_idx] = _clone_detached(value)
            observed_cache["attn_scores"][layer_idx] = _clone_detached(attn_scores)
            observed_cache["attn_masked_scores"][layer_idx] = _clone_detached(masked_scores)
            observed_cache["attn_probs"][layer_idx] = _clone_detached(attn_probs)
            if cache_clean_run:
                clean_cache["post_rope_q"][layer_idx] = _clone_detached(query)
                clean_cache["post_rope_k"][layer_idx] = _clone_detached(key)
                clean_cache["post_rope_v"][layer_idx] = _clone_detached(value)
                clean_cache["attn_scores"][layer_idx] = _clone_detached(attn_scores)
                clean_cache["attn_masked_scores"][layer_idx] = _clone_detached(masked_scores)
                clean_cache["attn_probs"][layer_idx] = _clone_detached(attn_probs)
            return attn_output, attn_probs

        llama_modeling.eager_attention_forward = wrapped_eager_attention_forward
        stack.callback(lambda: setattr(llama_modeling, "eager_attention_forward", original_eager_attention_forward))

        def build_mlp_cache_hook(layer_idx: int):
            def cache_hook(_module, inputs):
                intermediate_tensor = _get_pre_hook_tensor(inputs)
                observed_cache["mlp_intermediates"][layer_idx] = _clone_detached(intermediate_tensor)
                if cache_clean_run:
                    clean_cache["mlp_intermediates"][layer_idx] = _clone_detached(intermediate_tensor)
                return None

            return cache_hook

        def build_mlp_patch_hook(layer_idx: int, neuron_indices: List[int]):
            def patch_hook(_module, inputs):
                intermediate_tensor = _get_pre_hook_tensor(inputs)
                if clean_cache_to_restore is None or corrupted_mlp_cache is None:
                    raise ValueError("MLP neuron patching requires both clean_cache_to_restore and corrupted_mlp_cache")
                clean_intermediate = clean_cache_to_restore["mlp_intermediates"][layer_idx].to(
                    intermediate_tensor.device, intermediate_tensor.dtype
                )
                corrupted_intermediate = corrupted_mlp_cache[layer_idx].to(
                    intermediate_tensor.device, intermediate_tensor.dtype
                )
                patched_intermediate = clean_intermediate.clone()
                patched_intermediate[..., neuron_indices] = corrupted_intermediate[..., neuron_indices]
                observed_cache["mlp_intermediates"][layer_idx] = _clone_detached(patched_intermediate)
                return _restore_pre_hook_input_structure(patched_intermediate, inputs)

            return patch_hook

        def build_projection_hook(layer_idx: int, proj_name: str):
            def projection_hook(_module, _inputs, output):
                observed_cache[proj_name][layer_idx] = _clone_detached(output)
                if cache_clean_run:
                    clean_cache[proj_name][layer_idx] = _clone_detached(output)
                return output

            return projection_hook

        def build_attn_output_hook(layer_idx: int):
            def attn_output_hook(_module, _inputs, output):
                attn_output = output[0] if isinstance(output, tuple) else output
                observed_cache["attn_outputs"][layer_idx] = _clone_detached(attn_output)
                if cache_clean_run:
                    clean_cache["attn_outputs"][layer_idx] = _clone_detached(attn_output)
                    return output
                if clean_cache_to_restore is None:
                    return output
                clean_output = clean_cache_to_restore["attn_outputs"][layer_idx].to(attn_output.device, attn_output.dtype)
                return _restore_attn_output_structure(clean_output, output)

            return attn_output_hook

        def build_mlp_output_hook(layer_idx: int):
            def mlp_output_hook(_module, _inputs, output):
                observed_cache["mlp_outputs"][layer_idx] = _clone_detached(output)
                if cache_clean_run:
                    clean_cache["mlp_outputs"][layer_idx] = _clone_detached(output)
                    return output
                if clean_cache_to_restore is None:
                    return output
                if (
                    corrupted_mlp_cache is not None
                    and layer_idx in neurons_by_layer
                ):
                    return output
                clean_output = clean_cache_to_restore["mlp_outputs"][layer_idx].to(output.device, output.dtype)
                return clean_output

            return mlp_output_hook

        for layer_idx, layer in enumerate(layers):
            attn_module = getattr(layer, "self_attn", None)
            mlp_module = getattr(layer, "mlp", None)
            if attn_module is None or mlp_module is None:
                raise AttributeError(
                    f"Layer {layer_idx} of model {model.__class__.__name__} must expose both `self_attn` and `mlp`"
                )
            if clean_cache_to_restore is not None and layer_idx in head_patch_specs_by_layer:
                _validate_head_patch_specs(attn_module=attn_module, specs=head_patch_specs_by_layer[layer_idx])

            stack.enter_context(
                attn_module.q_proj.register_forward_hook(
                    build_projection_hook(layer_idx, "q_proj")
                )
            )
            stack.enter_context(
                attn_module.k_proj.register_forward_hook(
                    build_projection_hook(layer_idx, "k_proj")
                )
            )
            stack.enter_context(
                attn_module.v_proj.register_forward_hook(
                    build_projection_hook(layer_idx, "v_proj")
                )
            )
            stack.enter_context(attn_module.register_forward_hook(build_attn_output_hook(layer_idx)))

            down_proj = getattr(mlp_module, "down_proj", None)
            if down_proj is None:
                raise AttributeError(
                    f"Layer {layer_idx} of model {model.__class__.__name__} does not expose `mlp.down_proj`"
                )

            if cache_clean_run or cache_corrupted_mlp_run:
                stack.enter_context(down_proj.register_forward_pre_hook(build_mlp_cache_hook(layer_idx)))
            elif (
                clean_cache_to_restore is not None
                and corrupted_mlp_cache is not None
                and layer_idx in neurons_by_layer
                and layer_idx in clean_cache_to_restore["mlp_intermediates"]
                and layer_idx in corrupted_mlp_cache
            ):
                stack.enter_context(
                    down_proj.register_forward_pre_hook(build_mlp_patch_hook(layer_idx, neurons_by_layer[layer_idx]))
                )

            stack.enter_context(mlp_module.register_forward_hook(build_mlp_output_hook(layer_idx)))

        outputs = model.forward(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            output_attentions=False,
        )

    return {
        "outputs": outputs,
        "clean_cache": clean_cache if cache_clean_run else None,
        "observed_cache": observed_cache,
    }


@profile
def run_path_patching_pass(
    model: PreTrainedModel,
    input_ids: Tensor,
    attention_mask: Tensor,
    *,
    head_patch_specs: Optional[List[AttentionHeadPatchSpec]] = None,
    token_positions_to_patch: Optional[List[List[int]]] = None,
    perturbation_mode: PerturbationMode = "noise",
    embedding_noise_scale: float = 0.1,
    embedding_noise_seed: int = 114514,
    neuron_top_k: int = 64,
    monte_carlo_subset_k: int = 8,
    monte_carlo_num_samples: int = 32,
    monte_carlo_seed: int = 114514,
) -> Dict[str, Any]:
    if head_patch_specs is None or len(head_patch_specs) == 0:
        raise ValueError("head_patch_specs must be provided for Monte Carlo receiver evaluation")
    if monte_carlo_subset_k <= 0:
        raise ValueError(f"monte_carlo_subset_k must be positive, got {monte_carlo_subset_k}")
    if monte_carlo_num_samples <= 0:
        raise ValueError(f"monte_carlo_num_samples must be positive, got {monte_carlo_num_samples}")

    clean_run = run_decoder_forward_with_path_patching(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        cache_clean_run=True,
    )
    clean_cache = clean_run["clean_cache"]
    if clean_cache is None:
        raise RuntimeError("Clean run did not produce a clean cache")

    if perturbation_mode == "noise":
        corrupted_inputs_embeds, perturbation, token_positions_to_patch = make_token_position_perturbed_inputs_embeds(
            model=model,
            input_ids=input_ids,
            token_positions_to_patch=token_positions_to_patch,
            noise_scale=embedding_noise_scale,
            seed=embedding_noise_seed,
        )
        corrupted_forward_kwargs = {"inputs_embeds": corrupted_inputs_embeds}
    elif perturbation_mode == "replace":
        corrupted_input_ids, perturbation, token_positions_to_patch = make_token_position_replaced_input_ids(
            model=model,
            input_ids=input_ids,
            token_positions_to_patch=token_positions_to_patch,
            seed=embedding_noise_seed,
        )
        corrupted_forward_kwargs = {"input_ids": corrupted_input_ids}
    else:
        raise ValueError(f"Unsupported perturbation_mode: {perturbation_mode}")

    corrupted_run = run_decoder_forward_with_path_patching(
        model=model,
        attention_mask=attention_mask,
        clean_cache_to_restore=clean_cache,
        cache_corrupted_mlp_run=True,
        **corrupted_forward_kwargs,
    )
    corrupted_mlp_cache = corrupted_run["observed_cache"]["mlp_intermediates"]
    mlp_activation_deltas = _compute_mlp_activation_deltas(
        clean_mlp_intermediates=clean_cache["mlp_intermediates"],
        corrupted_mlp_intermediates=corrupted_mlp_cache,
    )
    embedding_facing_neurons = _select_topk_neurons_by_delta(
        mlp_activation_deltas=mlp_activation_deltas,
        top_k=neuron_top_k,
    )
    if not embedding_facing_neurons:
        raise RuntimeError("No embedding-facing neurons were identified from the corrupted run")
    if monte_carlo_subset_k > len(embedding_facing_neurons):
        raise ValueError(
            f"monte_carlo_subset_k={monte_carlo_subset_k} exceeds "
            f"the number of candidate neurons {len(embedding_facing_neurons)}"
        )

    candidate_tensor = torch.arange(len(embedding_facing_neurons))
    sample_generator = torch.Generator(device=candidate_tensor.device)
    sample_generator.manual_seed(monte_carlo_seed)

    monte_carlo_trials = []
    best_trial = None
    best_avg_kl = float("-inf")
    best_patched_run = None
    for sample_idx in range(monte_carlo_num_samples):
        sampled_indices = torch.randperm(
            len(embedding_facing_neurons),
            generator=sample_generator,
            device=candidate_tensor.device,
        )[:monte_carlo_subset_k].tolist()
        sampled_neurons = [embedding_facing_neurons[idx] for idx in sampled_indices]
        patched_run = run_decoder_forward_with_path_patching(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            clean_cache_to_restore=clean_cache,
            corrupted_mlp_cache=corrupted_mlp_cache,
            neurons_to_patch=sampled_neurons,
            head_patch_specs=head_patch_specs,
        )
        avg_kl, per_head_kl = _average_receiver_head_kl(
            clean_cache=clean_cache,
            patched_cache=patched_run["observed_cache"],
            head_patch_specs=head_patch_specs,
        )
        attention_score_deltas = {}
        attention_prob_deltas = {}
        for spec in head_patch_specs:
            clean_scores = clean_cache["attn_scores"][spec.layer_idx][:, spec.head_idx]
            patched_scores = patched_run["observed_cache"]["attn_scores"][spec.layer_idx][:, spec.head_idx]
            clean_probs = clean_cache["attn_probs"][spec.layer_idx][:, spec.head_idx]
            patched_probs = patched_run["observed_cache"]["attn_probs"][spec.layer_idx][:, spec.head_idx]
            attention_score_deltas[(spec.layer_idx, spec.head_idx, spec.receiver)] = _clone_detached(
                patched_scores - clean_scores
            )
            attention_prob_deltas[(spec.layer_idx, spec.head_idx, spec.receiver)] = _clone_detached(
                patched_probs - clean_probs
            )

        trial = {
            "sample_idx": sample_idx,
            "neurons_to_patch": sampled_neurons,
            "average_kl": avg_kl,
            "per_head_kl": per_head_kl,
            "attention_score_deltas": attention_score_deltas,
            "attention_prob_deltas": attention_prob_deltas,
        }
        monte_carlo_trials.append(trial)
        if avg_kl > best_avg_kl:
            best_avg_kl = avg_kl
            best_trial = trial
            best_patched_run = patched_run

    if best_trial is None or best_patched_run is None:
        raise RuntimeError("Monte Carlo search did not produce any valid trials")

    return {
        "clean_run": clean_run,
        "corrupted_run": corrupted_run,
        "clean_cache": clean_cache,
        "corrupted_mlp_cache": corrupted_mlp_cache,
        "token_positions_to_patch": token_positions_to_patch,
        "embedding_perturbation": perturbation,
        "mlp_activation_deltas": mlp_activation_deltas,
        "embedding_facing_neurons": embedding_facing_neurons,
        "best_neuron_subset": best_trial["neurons_to_patch"],
        "best_patched_run": best_patched_run,
        "best_average_kl": best_trial["average_kl"],
        "best_per_head_kl": best_trial["per_head_kl"],
        "best_attention_score_deltas": best_trial["attention_score_deltas"],
        "best_attention_prob_deltas": best_trial["attention_prob_deltas"],
        "monte_carlo_trials": monte_carlo_trials,
    }
