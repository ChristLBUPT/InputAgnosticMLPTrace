# extract_ioi_attentions.py
from __future__ import annotations

import copy
import json
import random
import argparse
from contextlib import ExitStack
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Literal, Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os.path as osp
from collections import defaultdict
from tqdm import tqdm, trange
import pickle as pkl
import sys

from ioi_dataset import (
    IOIDataset,
    BABA_TEMPLATES, BABA_LONG_TEMPLATES, BABA_LATE_IOS, BABA_EARLY_IOS,
    ABBA_TEMPLATES, ABBA_EARLY_IOS, ABBA_LATE_IOS,
    NAMES,
    PLACES,
    OBJECTS,
    HELDOUT_NAMES,
    HELDOUT_TEMPLATES,
    ABBA_HELDOUT_TEMPLATES,
    HELDOUT_PLACES,
    HELDOUT_OBJECTS,
)
repo_root = Path(__file__).resolve().parents[1]
if repo_root not in sys.path:
    sys.path.append(str(repo_root))
from path_patching import AttentionHeadPatchSpec, run_path_patching_pass

IOITags = Literal["S", "S2", "end", "IO"]
DatasetType = Literal["ioi"]
DEVICE="cuda:2"

def _get_model_device(model) -> torch.device:
    if hasattr(model, "device"):
        return torch.device(model.device)
    return next(model.parameters()).device


def _get_model_file_suffix(model_name: Union[str, Path]) -> str:
    model_name_str = str(model_name).rstrip('/')
    if model_name_str.endswith("open_llama_7b"):
        return ""
    if model_name_str.endswith("Mistral-7B"):
        return "_mistral7b"
    return "_13b"


def _with_model_file_suffix(path_like: Union[str, Path], model_name: Union[str, Path]) -> Path:
    path = Path(path_like)
    model_suffix = _get_model_file_suffix(model_name)
    if not model_suffix:
        return path
    if path.stem.endswith(model_suffix):
        return path
    return path.with_name(f"{path.stem}{model_suffix}{path.suffix}")

def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def batched_max_attended_adj(attn: torch.Tensor) -> torch.Tensor:
    # attn: [..., n, n]
    j = attn.argmax(dim=-1)  # [..., n]
    adj = torch.zeros_like(attn, dtype=torch.int)
    adj.scatter_(-1, j.unsqueeze(-1), 1)
    return adj

def choose_templates(prompt_type: Union[str, List[str]], val: bool = False) -> List[str]:
    if isinstance(prompt_type, list):
        return prompt_type
    if val:
        if prompt_type == "BABA":
            return HELDOUT_TEMPLATES
        if prompt_type == "ABBA":
            return ABBA_HELDOUT_TEMPLATES
        raise ValueError(f"Validation split is only implemented for BABA templates, got {prompt_type!r}.")
    if prompt_type == "BABA":
        return BABA_TEMPLATES + BABA_LONG_TEMPLATES + BABA_EARLY_IOS + BABA_LATE_IOS
    if prompt_type == "ABBA":
        return ABBA_TEMPLATES + ABBA_EARLY_IOS + ABBA_LATE_IOS
    raise ValueError(
        f"Unsupported prompt_type={prompt_type!r}. "
        "Use 'BABA', 'ABBA', or pass an explicit template list."
    )


def build_metadata_one_or_more_per_template(
    templates: List[str],
    examples_per_template: int = 1,
    val: bool = False,
) -> List[Dict[str, str]]:
    """
    Build deterministic prompt metadata so every template appears exactly
    `examples_per_template` times.
    """
    metadata: List[Dict[str, str]] = []
    n_templates = len(templates)
    names = HELDOUT_NAMES if val else NAMES
    places = HELDOUT_PLACES if val else PLACES
    objects = HELDOUT_OBJECTS if val else OBJECTS

    for rep in range(examples_per_template):
        for template_idx in range(n_templates):
            # pick distinct names deterministically
            io_name = names[(2 * (rep * n_templates + template_idx)) % len(names)]
            s_name = names[(2 * (rep * n_templates + template_idx) + 1) % len(names)]
            if io_name == s_name:
                s_name = names[(2 * (rep * n_templates + template_idx) + 2) % len(names)]

            place = places[(rep + template_idx) % len(places)]
            obj = objects[(rep + template_idx) % len(objects)]

            metadata.append(
                {
                    "IO": io_name,
                    "S": s_name,
                    "TEMPLATE_IDX": template_idx,
                    "[PLACE]": place,
                    "[OBJECT]": obj,
                }
            )
    return metadata


def build_ioi_dataset(
    tokenizer,
    prompt_type: Optional[Union[str, List[str]]] = None,
    examples_per_template: int = 1,
    prepend_bos: bool = False,
    val: bool = False,
) -> IOIDataset:
    if prompt_type is None:
        raise ValueError("prompt_type must be provided for IOI dataset construction.")
    templates = choose_templates(prompt_type, val=val)
    metadata = build_metadata_one_or_more_per_template(
        templates=templates,
        examples_per_template=examples_per_template,
        val=val,
    )

    dataset = IOIDataset.construct_from_ioi_prompts_metadata(
        templates=templates,
        ioi_prompts_data=metadata,
        N=len(metadata),
        tokenizer=tokenizer,
        prepend_bos=prepend_bos,
    )
    return dataset


def build_fact_dataset(
    tokenizer,
    data_source: str = "known_1000",
    data_path: Union[str, Path] = None,
    N: Optional[int] = None,
    prepend_bos: bool = False,
    val: bool = False,
) -> FactDataset:
    return FactDataset(
        data_source=data_source,
        data_path=data_path,
        tokenizer=tokenizer,
        N=N,
        prepend_bos=prepend_bos,
        val=val,
    )


def build_task_dataset(
    tokenizer,
    dataset_type: DatasetType,
    prompt_type: Optional[Union[str, List[str]]] = None,
    examples_per_template: int = 1,
    prepend_bos: bool = False,
    val: bool = False,
) -> Union[IOIDataset, FactDataset]:
    if dataset_type == "ioi":
        return build_ioi_dataset(
            tokenizer=tokenizer,
            prompt_type=prompt_type,
            examples_per_template=examples_per_template,
            prepend_bos=prepend_bos,
            val=val,
        )
    if dataset_type == "fact":
        return build_fact_dataset(
            data_source="known_1000",
            tokenizer=tokenizer,
            prepend_bos=prepend_bos,
            val=val,
        )
    if dataset_type == "winograd":
        return build_fact_dataset(
            data_source="winograd",
            tokenizer=tokenizer,
            prepend_bos=prepend_bos,
            val=val,
        )
    raise ValueError(f"Unsupported dataset_type={dataset_type!r}")


def get_dataset_role_labels(dataset: Union[IOIDataset, FactDataset]) -> List[str]:
    """used for neuron top-k caching"""
    if isinstance(dataset, FactDataset) and dataset.data_source == "known_1000":
        return ["relation", "end"]
    if isinstance(dataset, FactDataset) and dataset.data_source == "winograd":
        return ["choice1", "choice2", "pron", "end"]
    return [role for role in ["IO", "S", "S2", "end"] if role in dataset.word_idx]


def get_attention_role_pairs(dataset: Union[IOIDataset, FactDataset]) -> List[Tuple[str, Union[str, Tuple[str, ...]]]]:
    """used for attention recall"""
    if isinstance(dataset, FactDataset) and dataset.data_source == "known_1000":
        # return [("relation", "subject"), ("end", "subject")]
        return [("end", "subject")]
    if isinstance(dataset, FactDataset) and dataset.data_source == "winograd":
        # return [("pron", "choice1"), ("pron", "choice2")]
        # return [("pron", ("choice1", "choice2"))]
        return [("end", "pron"), ("end", "choice1"), ("end", "choice2"), ("pron", "choice1"), ("pron", "choice2"), ("pron", ("choice1", "choice2"))]
    return [("end", "IO"), ("end", "S2"), ("S2", "S")]


def _get_role_max_attention_layer_by_pair(
    head_pairs_by_role_pair: Dict[str, Dict[str, Any]],
) -> Dict[str, int]:
    role_to_max_layer = {}
    for pair_key, pair_spec in head_pairs_by_role_pair.items():
        if "," not in pair_key:
            raise ValueError(f"Role pair must look like 'dst,src', got {pair_key!r}")
        if not isinstance(pair_spec, dict) or "heads" not in pair_spec:
            raise ValueError(f"Role pair {pair_key!r} must contain `heads`.")
        dst_role, src_roles_str = [part.strip() for part in pair_key.split(",", maxsplit=1)]
        src_roles = tuple(role.strip() for role in src_roles_str.split("|") if role.strip())
        pair_roles = {dst_role, *_normalize_src_roles(src_roles)}
        if not pair_spec["heads"]:
            continue
        pair_max_layer = max(int(layer_idx) for layer_idx, _head_idx in pair_spec["heads"])
        for role in pair_roles:
            current_max_layer = role_to_max_layer.get(role)
            if current_max_layer is None or pair_max_layer > current_max_layer:
                role_to_max_layer[role] = pair_max_layer
    return role_to_max_layer


def _get_role_attention_layer_weights_by_pair(
    head_pairs_by_role_pair: Dict[str, Dict[str, Any]],
    num_layers: int,
) -> Dict[str, torch.Tensor]:
    role_to_layer_weights = defaultdict(lambda: torch.zeros(num_layers, dtype=torch.float32))
    for pair_key, pair_spec in head_pairs_by_role_pair.items():
        if "," not in pair_key:
            raise ValueError(f"Role pair must look like 'dst,src', got {pair_key!r}")
        if not isinstance(pair_spec, dict) or "heads" not in pair_spec:
            raise ValueError(f"Role pair {pair_key!r} must contain `heads`.")
        dst_role, src_roles_str = [part.strip() for part in pair_key.split(",", maxsplit=1)]
        src_roles = tuple(role.strip() for role in src_roles_str.split("|") if role.strip())
        pair_roles = {dst_role, *_normalize_src_roles(src_roles)}
        for layer_idx, _head_idx in pair_spec["heads"]:
            layer_idx = int(layer_idx)
            if layer_idx <= 0:
                continue
            for role in pair_roles:
                role_to_layer_weights[role][:layer_idx] += 1
        
        role_to_layer_weights[role] = (role_to_layer_weights[role] != 0).float()
    return dict(role_to_layer_weights)


def _allocate_topk_by_layer_weights(
    layer_weights: torch.Tensor,
    topk: int,
) -> List[int]:
    if layer_weights.ndim != 1:
        raise ValueError(f"layer_weights must be 1D, got shape {tuple(layer_weights.shape)}")
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")
    positive_mask = layer_weights > 0
    if not positive_mask.any():
        raise ValueError("layer_weights must contain at least one positive entry.")

    normalized_weights = layer_weights / layer_weights.sum()
    exact_quotas = normalized_weights * topk
    layer_quotas = torch.floor(exact_quotas).to(torch.int64)

    remaining = topk - int(layer_quotas.sum().item())
    if remaining > 0:
        remainders = (exact_quotas - layer_quotas.float()).tolist()
        ranked_layers = sorted(
            range(layer_weights.shape[0]),
            key=lambda layer_idx: (remainders[layer_idx], float(layer_weights[layer_idx])),
            reverse=True,
        )
        for layer_idx in ranked_layers:
            if remaining == 0:
                break
            if layer_weights[layer_idx] <= 0:
                continue
            layer_quotas[layer_idx] += 1
            remaining -= 1

    return [int(quota) for quota in layer_quotas.tolist()]


def _get_default_roles_to_patch(dataset: Union[IOIDataset, FactDataset]) -> Tuple[str, ...]:
    if isinstance(dataset, FactDataset):
        if dataset.data_source == "known_1000":
            return ("subject", "end")
        if dataset.data_source == "winograd":
            return ("pron",)
    return ("IO", "S", "S2")


def _get_sample_positions_to_patch(
    dataset: Union[IOIDataset, FactDataset],
    sample_idx: int,
    token_positions_to_patch: Optional[List[List[int]]] = None,
    token_position_roles_to_patch: Optional[Tuple[str, ...]] = None,
) -> List[int]:
    if token_positions_to_patch is not None:
        return sorted({int(position) for position in token_positions_to_patch[sample_idx]})

    roles_to_patch = token_position_roles_to_patch or _get_default_roles_to_patch(dataset)
    return sorted(
        {
            int(dataset.word_idx[role][sample_idx].item())
            for role in roles_to_patch
            if role in dataset.word_idx
        }
    )


def _slice_dataset(
    dataset: Union[IOIDataset, FactDataset],
    indices: List[int],
) -> Union[IOIDataset, FactDataset]:
    if isinstance(dataset, IOIDataset):
        return IOIDataset(
            prompt_type=dataset.prompt_type,
            N=len(indices),
            tokenizer=dataset.tokenizer,
            prompts=[copy.deepcopy(dataset.ioi_prompts[idx]) for idx in indices],
            prefixes=dataset.prefixes,
            prepend_bos=dataset.prepend_bos,
        )
    if isinstance(dataset, FactDataset):
        return FactDataset(
            data_source=dataset.data_source,
            tokenizer=dataset.tokenizer,
            records=[copy.deepcopy(dataset.facts[idx]) for idx in indices],
            prepend_bos=dataset.prepend_bos,
            val=dataset.val,
            val_ratio=dataset.val_ratio,
        )
    raise TypeError(f"Unsupported dataset type: {type(dataset)!r}")


def _get_pair_role_to_patch(pair_key: str, receiver: str) -> str:
    try:
        dst_role, src_role = [part.strip() for part in pair_key.split(",", maxsplit=1)]
    except ValueError as exc:
        raise ValueError(f"Role pair must look like 'dst,src', got {pair_key!r}") from exc
    if not dst_role or not src_role:
        raise ValueError(f"Role pair must look like 'dst,src', got {pair_key!r}")
    if receiver not in {"q", "k"}:
        raise ValueError(f"receiver must be exactly 'q' or 'k', got {receiver!r}")
    return dst_role if receiver == "q" else src_role


def _get_role_span(dataset: Union[IOIDataset, FactDataset], sample_idx: int, role: str) -> Tuple[int, int]:
    end_idx = int(dataset.word_idx[role][sample_idx].item())
    start_idx = int(dataset.word_idx.get(f"{role}_start", dataset.word_idx[role])[sample_idx].item())
    return start_idx, end_idx


def _normalize_src_roles(src_type: Union[str, Tuple[str, ...], List[str]]) -> Tuple[str, ...]:
    if isinstance(src_type, str):
        return (src_type,)
    src_roles = tuple(src_type)
    if not src_roles:
        raise ValueError("src_type must contain at least one source role.")
    return src_roles


def _format_src_roles(src_type: Union[str, Tuple[str, ...], List[str]]) -> str:
    return "|".join(_normalize_src_roles(src_type))


def _get_adjacency_matrix(
    dataset: Union[IOIDataset, FactDataset],
    data_idx: int,
    n_tokens: int,
    dst_type: str,
    src_type: Union[str, Tuple[str, ...], List[str]],
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    mat = torch.zeros(n_tokens, n_tokens, dtype=dtype or torch.float32)
    dst_idx = int(dataset.word_idx[dst_type][data_idx].item())
    for src_role in _normalize_src_roles(src_type):
        src_start_idx, src_end_idx = _get_role_span(dataset, data_idx, src_role)
        # mat[dst_idx, src_start_idx : src_end_idx + 1] = 1
        mat[dst_idx, src_end_idx] = 1
    return mat


def compute_attention_recall_hits(
    outputs,
    dataset: Union[IOIDataset, FactDataset],
    sample_idx: int,
    role_pairs: List[Tuple[str, Union[str, Tuple[str, ...]]]],
) -> Dict[str, torch.Tensor]:
    """
    return {role: Tensor[n_layers, n_heads]}
    """
    if outputs.attentions is None:
        raise ValueError("Model outputs do not include attentions.")

    attn = torch.stack([layer_attn.detach().cpu() for layer_attn in outputs.attentions], dim=0)[:, 0]
    n_layers, n_heads, seq_len, _ = attn.shape
    attn_adj = batched_max_attended_adj(attn)

    pair_hits = {}
    for dst_type, src_type in role_pairs:
        adj_matrix = _get_adjacency_matrix(
            dataset,
            sample_idx,
            seq_len,
            dst_type,
            src_type,
            dtype=attn_adj.dtype,
        )
        correct_mask = ((attn_adj == adj_matrix) & (adj_matrix != 0))
        pair_hits[f"{dst_type},{_format_src_roles(src_type)}"] = correct_mask.view(n_layers, n_heads, -1).sum(-1)
    return pair_hits 


def _get_target_position_and_token_id(
    dataset: Union[IOIDataset, FactDataset],
    input_ids: torch.Tensor,
    sample_idx: int,
) -> Tuple[int, int]:
    target_pos = int(dataset.word_idx["end"][sample_idx].item())
    if isinstance(dataset, FactDataset):
        target_token_id = int(dataset.target_tokenIDs[sample_idx])
    else:
        target_token_id = int(input_ids[0, target_pos + 1].item())
    return target_pos, target_token_id


def _get_role_positions(
    dataset: Union[IOIDataset, FactDataset],
    sample_idx: int,
    role: str,
) -> List[int]:
    return [int(dataset.word_idx[role][sample_idx].item())]


@torch.no_grad()
def collect_role_topk_mlp_neurons(
    model,
    tokenizer,
    dataset: Union[IOIDataset, FactDataset],
    topk: int = 10,
    device: Optional[Union[str, torch.device]] = None,
    role_labels: Optional[List[str]] = None,
    neuron_means: Optional[List[torch.Tensor]] = None,
) -> Dict[str, List[List[List[int]]]]:
    """
    Returns:
        role_topk_neurons:
            [role(d), layer(l), sample(l), topk_neurons(l)]
    """
    sys.path.append('..')
    from explaination import run_decoder_forward_with_mlp_cache

    if device is None:
        device = _get_model_device(model)
    device = torch.device(device)
    model.eval()

    if role_labels is None:
        role_labels = get_dataset_role_labels(dataset)

    num_layers = model.config.num_hidden_layers
    role_to_layer_topk = {
        role: [[] for _ in range(num_layers)]
        for role in role_labels
    }

    pbar = tqdm(range(len(dataset)), desc="Collecting MLP top-k neurons")
    for sample_idx in pbar:
        input_ids = dataset.toks[sample_idx].long().unsqueeze(0).to(device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
        _, _, mlp_cache = run_decoder_forward_with_mlp_cache(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            cache_mlp_activations=True,
        )

        for role in role_labels:
            token_pos = int(dataset.word_idx[role][sample_idx].item())
            for layer_idx in range(num_layers):
                layer_mlp_activation = mlp_cache[layer_idx]
                token_activation = layer_mlp_activation[0, token_pos]
                if neuron_means is not None:
                    token_activation = token_activation - neuron_means[layer_idx].to(
                        token_activation.device, token_activation.dtype
                    )
                _, topk_neurons = torch.topk(token_activation, topk)
                role_to_layer_topk[role][layer_idx].append(topk_neurons.detach().cpu().tolist())

    return role_to_layer_topk


def get_label_topk_activated_neuron_frequencies(
    label_mlp_topk_neurons: List[List[List[int]]],
) -> Dict[int, List[Tuple[int, int]]]:
    """
    Args:
        label_mlp_topk_neurons:
            [layer(l), sample(l), topk_neurons(l)]

    Returns:
        layer_to_neuron_frequencies:
            [layer(d), neuron_frequency_pair(l)]
    """
    layer_to_topk_activated_neuron_frequencies = {}
    for layer_idx, layer_topk_neurons in enumerate(label_mlp_topk_neurons):
        activation_frequency = defaultdict(int)
        for sample_topk_neurons in layer_topk_neurons:
            for neuron_idx in sample_topk_neurons:
                activation_frequency[int(neuron_idx)] += 1

        topk_neurons_with_frequencies = sorted(
            activation_frequency.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        layer_to_topk_activated_neuron_frequencies[layer_idx] = topk_neurons_with_frequencies
    return layer_to_topk_activated_neuron_frequencies


def get_all_role_neuron_frequency_tables(
    role_topk_neurons: Dict[str, List[List[List[int]]]],
) -> Dict[str, Dict[int, List[Tuple[int, int]]]]:
    """
    Args:
        role_topk_neurons:
            [role(d), layer(l), sample(l), topk_neurons(l)]

    Returns:
        role_frequency_tables:
            [role(d), layer(d), neuron_frequency_pair(l)]
    """
    return {
        role: get_label_topk_activated_neuron_frequencies(
            label_mlp_topk_neurons=role_topk_neurons[role],
        )
        for role in role_topk_neurons
    }


def get_global_topk_neurons_for_label(
    layer_to_neuron_frequencies: Dict[int, List[Tuple[int, int]]],
    topk: int = 100,
    balanced: bool = True,
) -> List[Tuple[int, int, int]]:
    """
    Args:
        layer_to_neuron_frequencies:
            [layer(d), neuron_frequency_pair(l)]

    Returns:
        global_topk_neurons:
            [global_topk_triplet(l)]
    """
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")
    if not layer_to_neuron_frequencies:
        return []

    if balanced:
        num_layers = len(layer_to_neuron_frequencies)
        per_layer_topk = max(1, topk // num_layers)
        layer_balanced_topk_neurons = []
        for layer_idx in sorted(layer_to_neuron_frequencies):
            neuron_frequencies = layer_to_neuron_frequencies[layer_idx]
            for neuron_idx, frequency in neuron_frequencies[:per_layer_topk]:
                layer_balanced_topk_neurons.append((int(layer_idx), int(neuron_idx), int(frequency)))
        return layer_balanced_topk_neurons

    all_layer_neurons = []
    for layer_idx, neuron_frequencies in layer_to_neuron_frequencies.items():
        for neuron_idx, frequency in neuron_frequencies:
            all_layer_neurons.append((int(layer_idx), int(neuron_idx), int(frequency)))
    return sorted(all_layer_neurons, key=lambda x: x[2], reverse=True)[:topk]


def get_global_topk_neurons_for_all_labels(
    role_frequency_tables: Dict[str, Dict[int, List[Tuple[int, int]]]],
    topk: int = 100,
    balanced: bool = True,
) -> Dict[str, List[Tuple[int, int, int]]]:
    """
    Args:
        role_frequency_tables:
            [role(d), layer(d), neuron_frequency_pair(l)]

    Returns:
        role_global_topk_neurons:
            [role(d), global_topk_triplet(l)]
    """
    return {
        role: get_global_topk_neurons_for_label(
            layer_to_neuron_frequencies=layer_freqs,
            topk=topk,
            balanced=balanced,
        )
        for role, layer_freqs in role_frequency_tables.items()
    }


@torch.no_grad()
def neuron_topk(
    dataset_type: DatasetType = "ioi",
    topk_per_sample: int = 10,
    global_topk: int = 200,
    balanced: bool = True,
    model_name: str = osp.expanduser("~/pretrained-models/open_llama_7b"),
    prompt_type: Optional[Union[str, List[str]]] = None,
    examples_per_template: int = 8,
    device: Optional[Union[str, torch.device]] = None,
    val: bool = False,
) -> Dict[str, Any]:
    if device is None:
        device = DEVICE if torch.cuda.is_available() else "cpu"

    if dataset_type == "ioi":
        roles_to_save = ["IO"]
    elif dataset_type == "fact":
        roles_to_save = ["end", "relation"]
    elif dataset_type == "winograd":
        raise NotImplementedError
        roles_to_save = ["pron"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prepend_bos = tokenizer.bos_token is not None

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map=device)
    model.eval()

    dataset = build_task_dataset(
        tokenizer=tokenizer,
        dataset_type=dataset_type,
        prompt_type=prompt_type,
        examples_per_template=examples_per_template,
        prepend_bos=prepend_bos,
        val=val,
    )

    role_topk_neurons = collect_role_topk_mlp_neurons(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        topk=topk_per_sample,
        device=device,
    )
    role_frequency_tables = get_all_role_neuron_frequency_tables(
        role_topk_neurons=role_topk_neurons,
    )
    role_global_topk_neurons = get_global_topk_neurons_for_all_labels(
        role_frequency_tables=role_frequency_tables,
        topk=global_topk,
        balanced=balanced,
    )

    if roles_to_save is None:
        roles_to_save = list(role_global_topk_neurons.keys())
    invalid_roles = [role for role in roles_to_save if role not in role_global_topk_neurons]
    if invalid_roles:
        raise ValueError(
            f"roles_to_save contains roles not available for dataset_type={dataset_type!r}: "
            f"{invalid_roles}. Available roles: {sorted(role_global_topk_neurons)}"
        )

    repo_root = Path(__file__).resolve().parents[1]
    output_dir = repo_root / "mechanism_results" / "neurons" / "empirical"
    output_dir.mkdir(parents=True, exist_ok=True)
    mode_suffix = "balanced" if balanced else "raw"
    output_path = _with_model_file_suffix(
        output_dir / f"neurons_{'_'.join(roles_to_save)}_{global_topk}-{mode_suffix}.json",
        model_name,
    )
    neuron_pairs = []
    for role in roles_to_save:
        neuron_pairs.extend(
            [
            [layer_idx, neuron_idx]
            for layer_idx, neuron_idx, _frequency in role_global_topk_neurons[role]
            ]
        )
    with open(output_path, "w") as f:
        json.dump(neuron_pairs, f, indent=2)
    saved_paths = {"combined": str(output_path)}

    result = {
        "dataset_type": dataset_type,
        "topk_per_sample": topk_per_sample,
        "global_topk": global_topk,
        "balanced": balanced,
        # "role_topk_neurons": role_topk_neurons,
        # "role_frequency_tables": role_frequency_tables,
        "role_global_topk_neurons": role_global_topk_neurons,
        "saved_paths": saved_paths,
    }
    print("neuron_topk_result:", result)
    return result


@torch.no_grad()
def probeless(
    dataset_type: DatasetType = "ioi",
    prompt_type: Optional[Union[str, List[str]]] = None,
    topk: int = 200,
    n_samples: int = -1,
    head_pairs_by_role_pair: Optional[Dict[str, Any]] = None,
    layer_selection_mode: Literal["global_topk", "weighted_layer_quota"] = "global_topk",
    model_name: str = osp.expanduser("~/pretrained-models/open_llama_7b"),
    examples_per_template: int = 8,
    device: Optional[Union[str, torch.device]] = None,
    val: bool = False,
) -> Dict[str, Any]:
    sys.path.append('..')
    from explaination import run_decoder_forward_with_mlp_cache

    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")
    if layer_selection_mode not in {"global_topk", "weighted_layer_quota"}:
        raise ValueError(
            f"layer_selection_mode must be 'global_topk' or 'weighted_layer_quota', got {layer_selection_mode!r}"
        )

    if device is None:
        device = DEVICE if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    if dataset_type == "ioi":
        roles_to_save = ["IO"]
    elif dataset_type == "fact":
        # roles_to_save = ["end", "relation"]
        roles_to_save = ["subject"]
    elif dataset_type == "winograd":
        roles_to_save = ["pron"]
    else:
        raise NotImplementedError(f"unknown dataset type `{dataset_type}`")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prepend_bos = tokenizer.bos_token is not None

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    model.eval()

    dataset = build_task_dataset(
        tokenizer=tokenizer,
        dataset_type=dataset_type,
        prompt_type=prompt_type,
        examples_per_template=examples_per_template,
        prepend_bos=prepend_bos,
        val=val,
    )

    effective_n_samples = len(dataset) if n_samples == -1 else min(n_samples, len(dataset))
    if effective_n_samples <= 0:
        raise ValueError(f"n_samples must select at least one sample, got {n_samples}")

    num_layers = model.config.num_hidden_layers
    intermediate_size = model.config.intermediate_size
    role_to_activation_diff = {}
    role_activation_means = {}
    role_to_max_attention_layer = (
        _get_role_max_attention_layer_by_pair(head_pairs_by_role_pair)
        if head_pairs_by_role_pair is not None
        else {}
    )
    role_to_layer_weights = (
        _get_role_attention_layer_weights_by_pair(head_pairs_by_role_pair, num_layers)
        if head_pairs_by_role_pair is not None
        else {}
    )

    for role in roles_to_save:
        role_activation_sum = torch.zeros(num_layers, intermediate_size, dtype=torch.float32)
        other_activation_sum = torch.zeros(num_layers, intermediate_size, dtype=torch.float32)
        role_token_count = 0
        other_token_count = 0

        for sample_idx in trange(effective_n_samples, desc=f"probeless {role}"):
            input_ids = dataset.toks[sample_idx].long().unsqueeze(0).to(device)
            attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
            _, _, mlp_cache = run_decoder_forward_with_mlp_cache(
                model=model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                cache_mlp_activations=True,
            )

            role_positions = _get_role_positions(dataset, sample_idx, role)
            if sample_idx <= 2:
                print(
                    f"[probeless] role={role} sample_idx={sample_idx} "
                    f"role_positions={role_positions} "
                    f"role_tokens={tokenizer.convert_ids_to_tokens(input_ids[0, role_positions])}"
                )
            other_positions = [position for position in range(input_ids.shape[1]) if position not in set(role_positions)]
            if not other_positions:
                continue

            for layer_idx in range(num_layers):
                layer_mlp_activation = mlp_cache[layer_idx][0].detach().float().cpu()
                role_activation_sum[layer_idx] += layer_mlp_activation[role_positions].sum(dim=0)
                other_activation_sum[layer_idx] += layer_mlp_activation[other_positions].sum(dim=0)

            role_token_count += len(role_positions)
            other_token_count += len(other_positions)

        if role_token_count == 0 or other_token_count == 0:
            raise RuntimeError(
                f"Unable to compute probeless statistics for role {role!r}: "
                f"role_token_count={role_token_count}, other_token_count={other_token_count}"
            )

        role_to_activation_diff[role] = (
            role_activation_sum / role_token_count
            - other_activation_sum / other_token_count
        )
        role_activation_means[role] = (
            role_activation_sum / role_token_count,
            other_activation_sum / other_token_count
        )

    output_dir = repo_root / "mechanism_results" / "neurons" / "probeless"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = _with_model_file_suffix(
        output_dir / f"neurons_{'_'.join(roles_to_save)}_{topk}-probeless.json",
        model_name,
    )
    mean_output_path = _with_model_file_suffix(
        output_dir / f"neuron_means_{'_'.join(roles_to_save)}-probeless.pkl",
        model_name,
    )

    role_top_neurons = {}
    combined_neuron_pairs = []
    for role in roles_to_save:
        role_diff = role_to_activation_diff[role]
        role_neuron_pairs = []
        role_scores = []
        if layer_selection_mode == "global_topk":
            max_attention_layer = role_to_max_attention_layer.get(role, num_layers)
            if max_attention_layer <= 0:
                raise ValueError(
                    f"Role {role!r} only maps to attention heads in layer 0, so there are no earlier MLP layers to rank."
                )
            candidate_role_diff = role_diff[:max_attention_layer]
            flat_diff = candidate_role_diff.reshape(-1)
            top_values, top_indices = torch.topk(flat_diff, k=min(topk, flat_diff.numel()))
            for flat_idx, score in zip(top_indices.tolist(), top_values.tolist()):
                layer_idx = flat_idx // intermediate_size
                neuron_idx = flat_idx % intermediate_size
                role_neuron_pairs.append([int(layer_idx), int(neuron_idx)])
                role_scores.append(float(score))
                combined_neuron_pairs.append([int(layer_idx), int(neuron_idx)])
            role_metadata = {"max_attention_layer": int(max_attention_layer)}
        else:
            layer_weights = role_to_layer_weights.get(role)
            if layer_weights is None or not (layer_weights > 0).any():
                raise ValueError(
                    f"Role {role!r} does not have any positive layer weights. "
                    "Provide head_pairs_by_role_pair with heads above layer 0 for weighted allocation."
                )
            layer_quotas = _allocate_topk_by_layer_weights(layer_weights, topk)
            for layer_idx, layer_topk in enumerate(layer_quotas):
                if layer_topk <= 0:
                    continue
                layer_scores = role_diff[layer_idx]
                top_values, top_indices = torch.topk(layer_scores, k=min(layer_topk, layer_scores.numel()))
                for neuron_idx, score in zip(top_indices.tolist(), top_values.tolist()):
                    role_neuron_pairs.append([int(layer_idx), int(neuron_idx)])
                    role_scores.append(float(score))
                    combined_neuron_pairs.append([int(layer_idx), int(neuron_idx)])
            role_metadata = {
                "layer_weights": [float(weight) for weight in layer_weights.tolist()],
                "layer_quotas": layer_quotas,
            }
        role_top_neurons[role] = {
            "neurons": role_neuron_pairs,
            "scores": role_scores,
            **role_metadata,
        }

    with open(output_path, "w") as f:
        json.dump(combined_neuron_pairs, f, indent=2)
    with open(mean_output_path, 'wb') as f:
        pkl.dump(role_activation_means, f)

    result = {
        "dataset_type": dataset_type,
        "topk": topk,
        "n_samples": effective_n_samples,
        "layer_selection_mode": layer_selection_mode,
        "saved_path": str(output_path),
        "role_top_neurons": role_top_neurons,
    }
    print("probeless_result:", result)
    return result


def run_model_and_extract_attentions(
    model,
    tokenizer,
    dataset: Union[IOIDataset, FactDataset],
    batch_size: int = 1,
    device: str = "cpu",
    use_attention_attribution: bool = False,
):
    """
    Returns:
        input_ids:      [batch, seq]
        attention_mask: [batch, seq]
        logits:         [batch, seq, vocab]
        attentions:     [batch, layer, head, seq, seq]
    """
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer must define pad_token_id for batched IOI runs.")

    input_rows = [tok_row.long() for tok_row in dataset.toks]

    all_logits = []
    all_attn = []

    model.eval()
    # model.to(device)

    head_corrects = defaultdict(lambda: defaultdict(int))

    role_pairs = get_attention_role_pairs(dataset)
    
    pbar = tqdm(total=dataset.N)
    for start in range(0, len(input_rows), batch_size):
        end = start + batch_size

        batch_rows = input_rows[start:end]
        batch_input_ids = torch.nn.utils.rnn.pad_sequence(
            batch_rows,
            batch_first=True,
            padding_value=tokenizer.pad_token_id,
        ).to(device)
        batch_attention_mask = (batch_input_ids != tokenizer.pad_token_id).long()

        if use_attention_attribution:
            batch_attn = []
            for sample_idx, sample_input_ids in enumerate(batch_input_ids):
                global_sample_idx = start + sample_idx
                sample_input_ids = sample_input_ids.unsqueeze(0)
                sample_attention_mask = batch_attention_mask[sample_idx].unsqueeze(0)
                target_pos, target_token_id = _get_target_position_and_token_id(
                    dataset=dataset,
                    input_ids=sample_input_ids,
                    sample_idx=global_sample_idx,
                )
                sample_attn_attr = compute_attention_attribution(
                    model=model,
                    input_ids=sample_input_ids,
                    attention_mask=sample_attention_mask,
                    target_pos=target_pos,
                    target_token_id=target_token_id,
                )
                batch_attn.append(sample_attn_attr)
            batch_attn = torch.stack(batch_attn, dim=0)
        else:
            with torch.no_grad():
                outputs = model(
                    input_ids=batch_input_ids,
                    attention_mask=batch_attention_mask,
                    output_attentions=True,
                    use_cache=False,
                    return_dict=True,
                )

            batch_attn = torch.stack(
                [att.detach().cpu() for att in outputs.attentions],
                dim=1,  # -> [b, layers, heads, seq, seq]
            )
        for sample_idx, attn in enumerate(batch_attn): # attn -> [layers, heads, seq, seq]
            n_layers, n_heads, seq_len, _ = attn.shape
            global_sample_idx = start + sample_idx
            attn_adj = batched_max_attended_adj(attn).to(attn.device)
            for end_type, start_type in role_pairs:
                if global_sample_idx <= 1:
                    print(f"TYPE: {end_type} -> {_format_src_roles(start_type)}")
                    print(tokenizer.convert_ids_to_tokens(batch_input_ids[sample_idx]))
                    end_idx = int(dataset.word_idx[end_type][global_sample_idx].item())
                    src_spans = [
                        _get_role_span(dataset, global_sample_idx, src_role)
                        for src_role in _normalize_src_roles(start_type)
                    ]
                    print(f"INDICES: {end_idx} -> {src_spans}")
                    print(f"END TOKEN: {tokenizer.convert_ids_to_tokens(batch_input_ids[sample_idx, end_idx : end_idx + 1])}")
                    for src_role, (start_idx, src_end_idx) in zip(_normalize_src_roles(start_type), src_spans):
                        print(
                            f"SRC TOKEN ({src_role}): "
                            f"{tokenizer.convert_ids_to_tokens(batch_input_ids[sample_idx, start_idx : src_end_idx + 1])}"
                        )
                adj_matrix = _get_adjacency_matrix(
                    dataset,
                    global_sample_idx,
                    seq_len,
                    end_type,
                    start_type,
                    dtype=attn_adj.dtype,
                ).to(attn.device)
                correct_mask = ((attn_adj == adj_matrix) & (adj_matrix != 0))
                n_corrects = correct_mask.view(n_layers, n_heads, -1).sum(-1).tolist()
                for layer_idx in range(n_layers):
                    for head_idx in range(n_heads):
                        head_corrects[f"{end_type},{_format_src_roles(start_type)}"][(layer_idx, head_idx)] += n_corrects[layer_idx][head_idx]
        
        pbar.update(batch_size)

    for type_pair in head_corrects:
        for layer_idx in range(n_layers):
            for head_idx in range(n_heads):
                head_corrects[type_pair][(layer_idx, head_idx)] = head_corrects[type_pair][(layer_idx, head_idx)] / dataset.N

    return head_corrects

def real_tokenize(tok, text):
    return tok.convert_ids_to_tokens(tok(text, return_tensors='pt').input_ids[0])

# def extract_end_to_role_attention(
#     attentions: torch.Tensor,
#     dataset: IOIDataset,
#     roles=("IO", "S", "S2"),
# ) -> Dict[str, torch.Tensor]:
#     """
#     Extract attention from the END position to selected semantic positions.

#     attentions: [batch, layer, head, seq, seq]

#     returns a dict:
#         role -> [batch, layer, head]
#     """
#     out: Dict[str, List[torch.Tensor]] = {role: [] for role in roles}

#     for b in range(attentions.size(0)):
#         end_idx = int(dataset.word_idx["end"][b])

#         for role in roles:
#             role_idx = int(dataset.word_idx[role][b])
#             # [layer, head]
#             out[role].append(attentions[b, :, :, end_idx, role_idx])

#     return {role: torch.stack(vals, dim=0) for role, vals in out.items()}


def decode_nonpad_tokens(tokenizer, input_ids_row: torch.Tensor, attention_mask_row: torch.Tensor):
    toks = []
    for tok_id, keep in zip(input_ids_row.tolist(), attention_mask_row.tolist()):
        if keep == 1:
            toks.append(tokenizer.decode([tok_id]))
    return toks


def build_json_metadata(
    tokenizer,
    dataset: IOIDataset,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> List[Dict]:
    records = []
    for i in range(len(dataset)):
        rec = {
            "example_idx": i,
            "sentence": dataset.sentences[i],
            "template_family": dataset.templates_by_prompt[i],
            "template_idx": int(dataset.ioi_prompts[i]["TEMPLATE_IDX"]),
            "IO": dataset.ioi_prompts[i]["IO"],
            "S": dataset.ioi_prompts[i]["S"],
            "io_token_id": int(dataset.io_tokenIDs[i]),
            "s_token_id": int(dataset.s_tokenIDs[i]),
            "word_idx": {k: int(v[i]) for k, v in dataset.word_idx.items()},
            "tokens": decode_nonpad_tokens(tokenizer, input_ids[i], attention_mask[i]),
        }
        records.append(rec)
    return records

def main(
    dataset_type: DatasetType = "ioi",
    prompt_type: Optional[Union[str, List[str]]] = None,
    val: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    use_attention_attribution: bool = False,
    model_name: str = osp.expanduser("~/pretrained-models/open_llama_7b"),
):
    # -----------------------------
    # (entrypoint) Configuration 
    # -----------------------------
    examples_per_template = 8     # 1 => one example for every template
    batch_size = 1
    seed = 0
    out_dir = Path("ioi_attn_out")

    assert batch_size == 1, f"Error, batch size != 1"
    # -----------------------------
    # Setup
    # -----------------------------
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = DEVICE if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prepend_bos = (tokenizer.bos_token is not None)

    model_kwargs = {}
    if use_attention_attribution:
        model_kwargs["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map=device, **model_kwargs).to(device)

    # -----------------------------
    # Build examples
    # -----------------------------
    dataset = build_task_dataset(
        tokenizer=tokenizer,
        dataset_type=dataset_type,
        prompt_type=prompt_type,
        examples_per_template=examples_per_template,
        prepend_bos=prepend_bos,
        val=val,
    )
    # for idx, prompt in enumerate(dataset.ioi_prompts):
    #     text = prompt['text']
    #     tokens = real_tokenize(tokenizer, text)
    #     print(*enumerate(tokens))
    #     print("IO:", tokens[io_idx := dataset.word_idx["IO"][idx]], io_idx)
    #     print("S:", tokens[s_idx := dataset.word_idx["S"][idx]], s_idx)
    #     print("S2:", tokens[s2_idx := dataset.word_idx["S2"][idx]], s2_idx)

    # breakpoint() 

    # -----------------------------
    # Run model + extract attentions
    # -----------------------------
    head_corrects = run_model_and_extract_attentions(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        batch_size=batch_size,
        device=device,
        use_attention_attribution=use_attention_attribution,
    )

    for attn_type in head_corrects:
        print(f'{attn_type}:')
        print(sorted(head_corrects[attn_type].items(), key=lambda x: x[1], reverse=True)[:10])
    
    score_mode = "_attn_attr" if use_attention_attribution else ""
    output_path = _with_model_file_suffix(
        out_dir / f"head_corrects_{dataset_type}{score_mode}.pkl",
        model_name,
    )
    print(f'dumping to {output_path}...')
    with open(output_path, 'wb') as f:
        pkl.dump(dict(head_corrects), f)
    
    # -----------------------------
    # Useful semantic slices:
    # attention from END -> {IO, S, S2}
    # -----------------------------
    # end_to_role = extract_end_to_role_attention(
    #     attentions=attentions,
    #     dataset=dataset,
    #     roles=("IO", "S", "S2"),
    # )

    # print("\nEND -> role attention shapes:")
    # for role, val in end_to_role.items():
    #     print(f"  {role}: {tuple(val.shape)}")  # [B, L, H]

    # -----------------------------
    # Save outputs
    # -----------------------------
    # meta = build_json_metadata(
    #     tokenizer=tokenizer,
    #     dataset=dataset,
    #     input_ids=input_ids,
    #     attention_mask=attention_mask,
    # )

    # This fucking dict is crazy, don't save it.
    # torch.save(
    #     {
    #         "model_name": model_name,
    #         "prompt_type": prompt_type,
    #         "examples_per_template": examples_per_template,
    #         "input_ids": input_ids,
    #         "attention_mask": attention_mask,
    #         "logits": logits,
    #         "attentions": attentions,      # [B, L, H, T, T]
    #         "end_to_IO": end_to_role["IO"],  # [B, L, H]
    #         "end_to_S": end_to_role["S"],    # [B, L, H]
    #         "end_to_S2": end_to_role["S2"],  # [B, L, H]
    #         "word_idx": {k: v.clone() for k, v in dataset.word_idx.items()},
    #         "sentences": dataset.sentences,
    #         "io_tokenIDs": dataset.io_tokenIDs,
    #         "s_tokenIDs": dataset.s_tokenIDs,
    #     },
    #     out_dir / "ioi_attentions.pt",
    # )

    # with open(out_dir / "ioi_metadata.json", "w", encoding="utf-8") as f:
    #     json.dump(meta, f, ensure_ascii=False, indent=2)

    # print(f"\nSaved:")
    # print(f"  {out_dir / 'ioi_attentions.pt'}")
    # print(f"  {out_dir / 'ioi_metadata.json'}")

@torch.no_grad()
def patch(
    neurons_to_patch: List[Tuple[int, int]],
    model=None,
    tokenizer=None,
    dataset: Optional[Union[IOIDataset, FactDataset]] = None,
    token_positions_to_patch: Optional[List[List[int]]] = None,
    token_position_roles_to_patch: Tuple[str, ...] = None,
    model_name: str = osp.expanduser("~/pretrained-models/open_llama_7b"),
    prompt_type: Optional[Union[str, List[str]]] = None,
    examples_per_template: int = 1,
    device: Optional[Union[str, torch.device]] = None,
    perturbation_mode: Literal["noise", "replace"] = "noise",
    embedding_noise_scale: float = 0.1,
    embedding_noise_seed: int = 114514,
    calculate_kl_divergence: bool = False,
) -> Dict[str, float]:
    """
    Run IOI neuron restoration patching one example at a time.

    The desired output is the template's [A] name, stored in IOIDataset as IO.
    Logits are read at dataset.word_idx["end"], i.e. the position predicting [A].
    """
    sys.path.append('..')
    from explaination import run_restoration_patching_pass

    if neurons_to_patch is None:
        raise ValueError("neurons_to_patch must be a list of (layer_idx, neuron_idx) pairs.")
    neurons_to_patch = [(int(layer_idx), int(neuron_idx)) for layer_idx, neuron_idx in neurons_to_patch]

    if device is None:
        device = _get_model_device(model) if model is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prepend_bos = tokenizer.bos_token is not None
    if dataset is None:
        dataset = build_task_dataset(
            tokenizer=tokenizer,
            dataset_type="ioi",
            prompt_type=prompt_type,
            examples_per_template=examples_per_template,
            prepend_bos=prepend_bos,
        )

    # if isinstance(dataset, FactDataset) and dataset.data_source == "winograd":
    #     raise NotImplementedError("patch() target-logit evaluation is not implemented for Winograd.")

    if model is None:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map=device).to(device)
    model.eval()

    if token_positions_to_patch is not None and len(token_positions_to_patch) != len(dataset):
        raise ValueError(
            f"token_positions_to_patch must have one entry per dataset item: "
            f"{len(token_positions_to_patch)} != {len(dataset)}"
        )

    clean_corrupted_total = 0.0
    patched_corrupted_total = 0.0
    clean_corrupted_kl_total = 0.0
    clean_patched_kl_total = 0.0
    role_pairs = get_attention_role_pairs(dataset)
    attention_recall_totals = None

    for sample_idx in (pbar := trange(len(dataset), desc="IOI neuron patching")):
        input_ids = dataset.toks[sample_idx].long().unsqueeze(0).to(device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)

        sample_positions = _get_sample_positions_to_patch(
            dataset=dataset,
            sample_idx=sample_idx,
            token_positions_to_patch=token_positions_to_patch,
            token_position_roles_to_patch=token_position_roles_to_patch,
        )

        patching_outputs = run_restoration_patching_pass(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            neurons_to_patch=neurons_to_patch,
            token_positions_to_patch=[sample_positions],
            perturbation_mode=perturbation_mode,
            embedding_noise_scale=embedding_noise_scale,
            embedding_noise_seed=embedding_noise_seed + sample_idx,
            run_corrupted_forward=True,
            output_attentions=True,
        )

        clean_outputs = patching_outputs["clean_outputs"]
        corrupted_outputs = patching_outputs["corrupted_outputs"]
        patched_outputs = patching_outputs["patched_outputs"]

        target_pos = int(dataset.word_idx["end"][sample_idx].item())
        # For FactDataset, the answer is not in the prompt; use the stored target token.
        if isinstance(dataset, FactDataset):
            target_token_id = int(dataset.target_tokenIDs[sample_idx])
        else:
            target_token_id = int(input_ids[0, target_pos + 1].item())

        if sample_idx <= 1:
            pbar.write(str(list(enumerate(tokenizer.convert_ids_to_tokens(input_ids[0])))))
            pbar.write(
                f"tokens to patch: {sample_positions} "
                f"{tokenizer.convert_ids_to_tokens(input_ids[0, sample_positions])}"
            )
            pbar.write(
                f"target position: {target_pos} "
                f"{tokenizer.convert_ids_to_tokens([input_ids[0, target_pos]])}"
            )
            pbar.write(
                f"target_token: {tokenizer.convert_ids_to_tokens([target_token_id])[0]}"
            )

        clean_logit = clean_outputs.logits[0, target_pos, target_token_id].detach().cpu()
        corrupted_logit = corrupted_outputs.logits[0, target_pos, target_token_id].detach().cpu()
        patched_logit = patched_outputs.logits[0, target_pos, target_token_id].detach().cpu()
        clean_minus_corrupted = clean_logit - corrupted_logit
        patched_minus_corrupted = patched_logit - corrupted_logit

        clean_attention_hits = compute_attention_recall_hits(
            clean_outputs,
            dataset=dataset,
            sample_idx=sample_idx,
            role_pairs=role_pairs,
        )
        corrupted_attention_hits = compute_attention_recall_hits(
            corrupted_outputs,
            dataset=dataset,
            sample_idx=sample_idx,
            role_pairs=role_pairs,
        )
        patched_attention_hits = compute_attention_recall_hits(
            patched_outputs,
            dataset=dataset,
            sample_idx=sample_idx,
            role_pairs=role_pairs,
        )
        if attention_recall_totals is None:
            attention_recall_totals = {
                pair_name: {
                    "clean": hits.clone(),
                    "corrupted": torch.zeros_like(hits),
                    "patched": torch.zeros_like(hits),
                }
                for pair_name, hits in clean_attention_hits.items()
            }
            for pair_name in attention_recall_totals:
                attention_recall_totals[pair_name]["corrupted"] = corrupted_attention_hits[pair_name].clone()
                attention_recall_totals[pair_name]["patched"] = patched_attention_hits[pair_name].clone()
        else:
            for pair_name in attention_recall_totals:
                attention_recall_totals[pair_name]["clean"] += clean_attention_hits[pair_name]
                attention_recall_totals[pair_name]["corrupted"] += corrupted_attention_hits[pair_name]
                attention_recall_totals[pair_name]["patched"] += patched_attention_hits[pair_name]

        clean_corrupted_total += clean_minus_corrupted.item()
        patched_corrupted_total += patched_minus_corrupted.item()
        n_seen = sample_idx + 1

        postfix = dict(
            # clean_diff=f"{clean_minus_corrupted.item():.4f}",
            # patched_diff=f"{patched_minus_corrupted.item():.4f}",
            ld_clean=f"{clean_corrupted_total / n_seen:.4f}",
            ld_patched=f"{patched_corrupted_total / n_seen:.4f}",
        )
        if calculate_kl_divergence:
            clean_logits = clean_outputs.logits[0, target_pos]
            corrupted_logits = corrupted_outputs.logits[0, target_pos]
            patched_logits = patched_outputs.logits[0, target_pos]

            clean_probs = torch.nn.functional.softmax(clean_logits, dim=-1)
            corrupted_log_probs = torch.nn.functional.log_softmax(corrupted_logits, dim=-1)
            patched_log_probs = torch.nn.functional.log_softmax(patched_logits, dim=-1)
            clean_corrupted_kl = torch.nn.functional.kl_div(
                corrupted_log_probs,
                clean_probs,
                reduction="sum",
            ).detach().cpu()
            clean_patched_kl = torch.nn.functional.kl_div(
                patched_log_probs,
                clean_probs,
                reduction="sum",
            ).detach().cpu()

            clean_corrupted_kl_total += clean_corrupted_kl.item()
            clean_patched_kl_total += clean_patched_kl.item()
            postfix.update(
                kl_clean=f"{clean_corrupted_kl_total / n_seen:.4f}",
                kl_patched=f"{clean_patched_kl_total / n_seen:.4f}",
            )

        pbar.set_postfix(**postfix)

    n_examples = len(dataset)
    result = {
        "ld_clean": clean_corrupted_total / n_examples,
        "ld_patched": patched_corrupted_total / n_examples,
    }
    if attention_recall_totals is not None:
        attention_recall_tensors = {
            pair_name: {
                run_name: run_hits.float() / n_examples
                for run_name, run_hits in run_totals.items()
            }
            for pair_name, run_totals in attention_recall_totals.items()
        }
        result["attention_recalls"] = {
            pair_name: {
                run_name: torch.topk(run_hits.view(-1), k=min(10, run_hits.numel())).values.mean().item()
                for run_name, run_hits in run_totals.items()
            }
            for pair_name, run_totals in attention_recall_tensors.items()
        }
        # if isinstance(dataset, FactDataset):
        #     raise NotImplementedError("attention recall printing is not implemented for FactDataset.")
        pair_names = get_attention_role_pairs(dataset)
        for dst_name, src_name in pair_names:
            if f'{dst_name},{_format_src_roles(src_name)}' in attention_recall_tensors:
                print(f'attention recall for `{pair_name}`')
                for run_name, run_hits in attention_recall_tensors[pair_name].items():
                    flat_hits = [
                        (layer_idx, head_idx, run_hits[layer_idx, head_idx].item())
                        for layer_idx in range(run_hits.shape[0])
                        for head_idx in range(run_hits.shape[1])
                    ]
                    top10_heads = sorted(flat_hits, key=lambda x: x[2], reverse=True)[:10]
                    top_10_head_recalls = [(layer_idx, head_idx, round(score * 100, 2)) for layer_idx, head_idx, score in top10_heads]
                    # print(f"{run_name}: {(top_10_head_recalls := [(layer_idx, head_idx, round(score * 100, 2)) for layer_idx, head_idx, score in top10_heads])}")
                    print(f"{run_name} top-10 average: {np.mean([each[2] for each in top_10_head_recalls])}")
    if calculate_kl_divergence:
        result["kl_clean"] = clean_corrupted_kl_total / n_examples
        result["kl_patched"] = clean_patched_kl_total / n_examples

    return result


def compute_attention_attribution(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target_pos: int,
    target_token_id: int,
) -> torch.Tensor:
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_attentions=True,
        use_cache=False,
        return_dict=True,
    )
    if outputs.attentions is None:
        raise ValueError("Model outputs do not include attentions.")

    attentions = outputs.attentions
    for attn in attentions:
        attn.retain_grad()

    target_logit = outputs.logits[0, target_pos, target_token_id]
    model.zero_grad(set_to_none=True)
    target_logit.backward()

    return torch.stack(
        [(attn.grad * attn).detach().cpu()[0] for attn in attentions],
        dim=0,
    )  # [layers, heads, seq, seq]


def attention_attribution(
    dataset_type: DatasetType = "ioi",
    topk: int = 100,
    n_samples: int = -1,
    model_name: str = osp.expanduser("~/pretrained-models/open_llama_7b"),
    prompt_type: Optional[Union[str, List[str]]] = None,
    examples_per_template: int = 8,
    device: Optional[Union[str, torch.device]] = None,
    val: bool = False,
) -> Dict[str, Any]:
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")

    if device is None:
        device = DEVICE if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prepend_bos = tokenizer.bos_token is not None

    dataset = build_task_dataset(
        tokenizer=tokenizer,
        dataset_type=dataset_type,
        prompt_type=prompt_type,
        examples_per_template=examples_per_template,
        prepend_bos=prepend_bos,
        val=val,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        attn_implementation="eager",
        torch_dtype=torch.bfloat16,
        device_map=device
    )
    model.eval()

    n_samples = len(dataset) if n_samples == -1 else min(n_samples, len(dataset))
    result_lines = []

    for sample_idx in (pbar := trange(n_samples, desc="Attention attribution")):
        input_ids = dataset.toks[sample_idx].long().unsqueeze(0).to(device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)

        target_pos, target_token_id = _get_target_position_and_token_id(
            dataset=dataset,
            input_ids=input_ids,
            sample_idx=sample_idx,
        )

        attn_attr = compute_attention_attribution(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            target_pos=target_pos,
            target_token_id=target_token_id,
        )
        display_input_ids = input_ids[0]
        position_offset = 0
        if tokenizer.bos_token_id is not None and int(input_ids[0, 0].item()) == int(tokenizer.bos_token_id):
            attn_attr = attn_attr[:, :, 1:, 1:]
            display_input_ids = input_ids[0, 1:]
            position_offset = 1
        seq_len = attn_attr.shape[-1]
        flat_attr = attn_attr.reshape(-1)
        _, flat_topk_indices = torch.topk(flat_attr, k=min(topk, flat_attr.numel()))

        sample_pair_counts = defaultdict(int)
        for flat_idx in flat_topk_indices.tolist():
            src_idx = flat_idx % seq_len
            dst_idx = (flat_idx // seq_len) % seq_len
            sample_pair_counts[(src_idx, dst_idx)] += 1

        sample_pairs_by_dst = defaultdict(list)
        for (src_idx, dst_idx), frequency in sample_pair_counts.items():
            sample_pairs_by_dst[dst_idx].append((src_idx, frequency))

        result_lines.extend(
            [
                f"sample_idx: {int(sample_idx)}",
                "tokens: " + " ".join(tokenizer.convert_ids_to_tokens(display_input_ids)),
                f"target_pos: {int(target_pos - position_offset)}",
                f"target_token: {tokenizer.convert_ids_to_tokens([target_token_id])[0]}",
            ]
        )
        for dst_idx in range(display_input_ids.shape[0]):
            if dst_idx not in sample_pairs_by_dst:
                continue
            dst_token = tokenizer.convert_ids_to_tokens([int(display_input_ids[dst_idx].item())])[0]
            ranked_src_entries = sorted(sample_pairs_by_dst[dst_idx], key=lambda entry: (-entry[1], entry[0]))
            src_entries = ", ".join(
                f"#{rank} ({dst_token}, {tokenizer.convert_ids_to_tokens([int(display_input_ids[src_idx].item())])[0]}) x{frequency}"
                for rank, (src_idx, frequency) in enumerate(ranked_src_entries, start=1)
            )
            result_lines.append(f"{dst_idx}: {dst_token}: {src_entries}")
        result_lines.append("")

        pbar.set_postfix(
            target_token=tokenizer.convert_ids_to_tokens([target_token_id])[0],
            sample_pairs=len(sample_pair_counts),
        )

    output_dir = repo_root / "mechanism_results" / "attention_attribution"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = _with_model_file_suffix(
        output_dir / f"attention_attribution_{dataset_type}_{topk}.txt",
        model_name,
    )
    with open(output_path, "w") as f:
        f.write("\n".join(result_lines))

    output = {
        "dataset_type": dataset_type,
        "topk": topk,
        "n_samples": n_samples,
        "saved_path": str(output_path),
    }
    print("attention_attribution_result:", output)
    return output


def compute_mlp_attribution_for_attention_objective(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    interested_edges: List[Tuple[int, int, int, int]],
    mlp_token_position: int,
) -> torch.Tensor:
    if not interested_edges:
        raise ValueError("interested_edges must be non-empty.")

    from explaination import get_decoder_layers

    layers = get_decoder_layers(model)
    mlp_cache: Dict[int, torch.Tensor] = {}

    with ExitStack() as stack:
        def make_down_proj_pre_hook(layer_idx: int):
            def hook(_module, inputs):
                neuron_values = inputs[0]
                neuron_values.retain_grad()
                mlp_cache[layer_idx] = neuron_values
                return None
            return hook

        for layer_idx, layer in enumerate(layers):
            mlp_module = getattr(layer, "mlp", None)
            if mlp_module is None:
                raise AttributeError(
                    f"Layer {layer_idx} of model {model.__class__.__name__} does not expose an `mlp` module"
                )
            down_proj = getattr(mlp_module, "down_proj", None)
            if down_proj is None:
                raise AttributeError(
                    f"Layer {layer_idx} of model {model.__class__.__name__} does not expose `mlp.down_proj`"
                )
            stack.enter_context(down_proj.register_forward_pre_hook(make_down_proj_pre_hook(layer_idx)))

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            use_cache=False,
            return_dict=True,
        )
        if outputs.attentions is None:
            raise ValueError("Model outputs do not include attentions.")

        objective = torch.stack(
            [
                outputs.attentions[layer_idx][0, head_idx, dst_pos, src_pos]
                for layer_idx, head_idx, dst_pos, src_pos in interested_edges
            ]
        ).sum()
        model.zero_grad(set_to_none=True)
        objective.backward()

    mlp_attr_by_layer = []
    n_zero_grads = 0
    for layer_idx in range(len(layers)):
        act = mlp_cache[layer_idx]
        act_grad = act.grad
        if act_grad is None:
            act_grad = torch.zeros_like(act)
            n_zero_grads += 1
        mlp_attr_by_layer.append((act * act_grad)[0, mlp_token_position].detach().float().cpu())
        # mlp_attr_by_layer.append((act_grad)[0, mlp_token_position].detach().float().cpu())
    # print(f"{n_zero_grads} of {len(layers)} layer MLP modules doesn't have grad")
    return torch.stack(mlp_attr_by_layer, dim=0)


def run_attention_mlp_attribution_experiment(
    dataset_type: DatasetType = "ioi",
    prompt_type: Optional[Union[str, List[str]]] = None,
    n_samples: int = -1,
    head_pairs_by_role_pair: Optional[Dict[str, Any]] = None,
    topk: int = 200,
    aggregation_mode: Literal["mean_attr", "topk_frequency"] = "mean_attr",
    model_name: str = osp.expanduser("~/pretrained-models/open_llama_7b"),
    examples_per_template: int = 8,
    device: Optional[Union[str, torch.device]] = None,
    val: bool = False,
) -> Dict[str, Any]:
    if not head_pairs_by_role_pair:
        raise ValueError("head_pairs_by_role_pair must be provided for attention -> MLP attribution.")
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")
    if aggregation_mode not in {"mean_attr", "topk_frequency"}:
        raise ValueError(
            f"aggregation_mode must be one of 'mean_attr' or 'topk_frequency', got {aggregation_mode!r}"
        )

    if device is None:
        device = DEVICE if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prepend_bos = tokenizer.bos_token is not None

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        attn_implementation="eager",
        torch_dtype=torch.bfloat16,
        device_map=device
    )
    model.eval()

    dataset = build_task_dataset(
        tokenizer=tokenizer,
        dataset_type=dataset_type,
        prompt_type=prompt_type,
        examples_per_template=examples_per_template,
        prepend_bos=prepend_bos,
        val=val,
    )

    effective_n_samples = len(dataset) if n_samples == -1 else min(n_samples, len(dataset))
    if effective_n_samples <= 0:
        raise ValueError(f"n_samples must select at least one sample, got {n_samples}")

    combined_top_neurons = []
    pair_results = {}
    num_layers = model.config.num_hidden_layers
    intermediate_size = model.config.intermediate_size

    for pair_key, pair_spec in head_pairs_by_role_pair.items():
        if "," not in pair_key:
            raise ValueError(f"Role pair must look like 'dst,src', got {pair_key!r}")
        if not isinstance(pair_spec, dict):
            raise ValueError(f"Role pair {pair_key!r} must map to a dict, got {type(pair_spec)!r}")
        if "heads" not in pair_spec or "receiver" not in pair_spec:
            raise ValueError(f"Role pair {pair_key!r} must contain `heads` and `receiver`.")

        dst_role, src_role = [part.strip() for part in pair_key.split(",", maxsplit=1)]
        for role in (dst_role, src_role):
            if role not in dataset.word_idx:
                raise ValueError(
                    f"Role {role!r} from pair {pair_key!r} is not available for dataset_type={dataset_type!r}. "
                    f"Available roles: {sorted(dataset.word_idx)}"
                )

        receiver = pair_spec["receiver"]
        if receiver not in {"q", "k"}:
            raise ValueError(f"Role pair {pair_key!r} has invalid receiver {receiver!r}; expected 'q' or 'k'.")
        heads = [(int(layer_idx), int(head_idx)) for layer_idx, head_idx in pair_spec["heads"]]
        if not heads:
            raise ValueError(f"Role pair {pair_key!r} has an empty head list.")

        running_mean_attr = torch.zeros(num_layers, intermediate_size, dtype=torch.float32)
        neuron_frequency = defaultdict(int)
        for local_sample_idx in trange(effective_n_samples, desc=f"attention->mlp {pair_key} receiver={receiver}"):
            input_ids = dataset.toks[local_sample_idx].long().unsqueeze(0).to(device)
            attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)

            dst_pos = int(dataset.word_idx[dst_role][local_sample_idx].item())
            src_pos = int(dataset.word_idx[src_role][local_sample_idx].item())
            earlier_pos, later_pos = sorted((dst_pos, src_pos))
            mlp_token_position = earlier_pos if receiver == "q" else later_pos
            interested_edges = [
                (layer_idx, head_idx, dst_pos, src_pos)
                for layer_idx, head_idx in heads
            ]

            sample_attr = compute_mlp_attribution_for_attention_objective(
                model=model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                interested_edges=interested_edges,
                mlp_token_position=mlp_token_position,
            )
            if aggregation_mode == "mean_attr":
                running_mean_attr += sample_attr / effective_n_samples
            else:
                flat_sample_attr = sample_attr.reshape(-1)
                _, sample_top_indices = torch.topk(flat_sample_attr, k=min(topk, flat_sample_attr.numel()))
                for flat_idx in sample_top_indices.tolist():
                    layer_idx = flat_idx // intermediate_size
                    neuron_idx = flat_idx % intermediate_size
                    neuron_frequency[(int(layer_idx), int(neuron_idx))] += 1

        pair_top_neurons = []
        pair_top_scores = []
        if aggregation_mode == "mean_attr":
            flat_mean_attr = running_mean_attr.reshape(-1)
            top_values, top_indices = torch.topk(flat_mean_attr, k=min(topk, flat_mean_attr.numel()))
            for flat_idx, score in zip(top_indices.tolist(), top_values.tolist()):
                layer_idx = flat_idx // intermediate_size
                neuron_idx = flat_idx % intermediate_size
                pair_top_neurons.append([int(layer_idx), int(neuron_idx)])
                pair_top_scores.append(float(score))
                combined_top_neurons.append([int(layer_idx), int(neuron_idx)])
        else:
            ranked_neurons = sorted(neuron_frequency.items(), key=lambda item: item[1], reverse=True)[:topk]
            for (layer_idx, neuron_idx), frequency in ranked_neurons:
                pair_top_neurons.append([int(layer_idx), int(neuron_idx)])
                pair_top_scores.append(int(frequency))
                combined_top_neurons.append([int(layer_idx), int(neuron_idx)])

        pair_results[pair_key] = {
            "receiver": receiver,
            "top_neurons": pair_top_neurons,
            "top_scores": pair_top_scores,
        }

    output_dir = repo_root / "mechanism_results" / "neurons" / "attention_mlp_attribution"
    output_dir.mkdir(parents=True, exist_ok=True)
    # output_path = output_dir / f"attention_mlp_attribution_{dataset_type}_{effective_n_samples}_samples.json"
    output_path = _with_model_file_suffix(
        output_dir / f"attention_mlp_attribution_{dataset_type}_multiply_activation_{effective_n_samples}_samples.json",
        model_name,
    )
    with open(output_path, "w") as f:
        json.dump(combined_top_neurons, f, indent=2)

    result = {
        "dataset_type": dataset_type,
        "n_samples": effective_n_samples,
        "topk": topk,
        "aggregation_mode": aggregation_mode,
        "saved_path": str(output_path),
        "pair_results": pair_results,
    }
    print("attention_mlp_attribution_result:", result)
    return result


def generate_random_neuron_pairs(
    model,
    n_neurons: int,
    seed: int = 114514,
) -> List[Tuple[int, int]]:
    num_layers = model.config.num_hidden_layers
    intermediate_size = model.config.intermediate_size
    total_n_neurons = num_layers * intermediate_size

    rng = random.Random(seed)
    flat_indices = rng.sample(range(total_n_neurons), k=n_neurons)
    return [
        (idx // intermediate_size, idx % intermediate_size)
        for idx in flat_indices
    ]


def run_patch_experiment(
    calculate_kl_divergence: bool = True,
    seeds: List[int] = None,
    dataset_type: DatasetType = "ioi",
    prompt_type: Optional[Union[str, List[str]]] = None,
    neuronset_file_name: str = None,
    val: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    random_run: bool = False,
    model_name: str = osp.expanduser("~/pretrained-models/open_llama_7b"),
) -> Dict[int, Dict[str, Dict[str, float]]]:
    """
    entrypoint
    """
    if seeds is None:
        seeds = [114]
    repo_root = Path(__file__).resolve().parents[1]
    assert neuronset_file_name is not None, f"`{neuronset_file_name}` not given!"
    # neuronset_file_name = "resid/neurons_end_S2_200.json"
    # neuronset_file_name = "compose_and_resid/neurons_end_S2_200.json"
    # neuronset_file_name = "path_patching/path_patching_ioi_128samples.json"
    # neuronset_file_name = "empirical/neurons_S2_200-balanced.json"
    # neuron_path = repo_root / "mechanism_results" / "neurons" / neuronset_file_name 
    neuron_path = _with_model_file_suffix(neuronset_file_name, model_name)
    
    with open(neuron_path, 'r') as f:
        mechanism_neuron_pairs = [tuple(each) for each in json.load(f)]
    print(f"`{neuronset_file_name}` has {len(mechanism_neuron_pairs)} neurons to patch")

    examples_per_template = 8
    if device is None:
        device = DEVICE if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prepend_bos = tokenizer.bos_token is not None

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map=device).to(device)
    model.eval()

    dataset = build_task_dataset(
        tokenizer=tokenizer,
        dataset_type=dataset_type,
        prompt_type=prompt_type,
        examples_per_template=examples_per_template,
        prepend_bos=prepend_bos,
        val=val,
    )

    if dataset_type == 'ioi':
        roles_to_patch = ['IO']#['IO', 'S', 'S2']
    elif dataset_type == 'fact':
        # roles_to_patch = ['end', 'relation']
        roles_to_patch = ['subject']
    elif dataset_type == 'winograd':
        # raise NotImplementedError("winograd not supported yet")
        roles_to_patch = ['pron']
    else:
        raise NotImplementedError(f"unknown dataset type `{dataset_type}`")

    total_results = {}
    for seed in seeds:
        set_seed(seed)
        print(f"seed: {seed}")
        if random_run:
            random_neuron_pairs = generate_random_neuron_pairs(
                model=model,
                n_neurons=len(mechanism_neuron_pairs),
                seed=seed,
            )
            print("random neuron patching")
            random_result = patch(
                random_neuron_pairs,
                model=model,
                tokenizer=tokenizer,
                dataset=dataset,
                device=device,
                embedding_noise_seed=seed,
                token_position_roles_to_patch=roles_to_patch,
                calculate_kl_divergence=calculate_kl_divergence,
            )
            total_results[seed] = {
                "random": random_result,
            }
        print("mechanism neuron patching")
        mechanism_result = patch(
            mechanism_neuron_pairs,
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            device=device,
            embedding_noise_seed=seed,
            token_position_roles_to_patch=roles_to_patch,
            calculate_kl_divergence=calculate_kl_divergence,
        )
        if random_run:
            total_results[seed]["mechanism"] = mechanism_result
        else:
            total_results[seed] = {
                "mechanism": mechanism_result,
            }

    summary_metrics = ["kl_clean", "kl_patched", "ld_clean", "ld_patched"]
    summary_by_run = {}
    for run_key in ("random", "mechanism"):
        run_entries = [
            seed_result[run_key]
            for seed_result in total_results.values()
            if run_key in seed_result
        ]
        if not run_entries:
            continue
        summary_by_run[run_key] = {}
        for metric_name in summary_metrics:
            metric_values = [
                float(run_entry[metric_name])
                for run_entry in run_entries
                if metric_name in run_entry
            ]
            if metric_values:
                summary_by_run[run_key][metric_name] = sum(metric_values) / len(metric_values)

    output_dir = repo_root / "mechanism_results" / "patching"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / Path(*neuron_path.parts[-2:])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(total_results, f, indent=2)
    print("total_results:", total_results)
    if len(seeds) > 1:
        print("multi-seed averages:", summary_by_run)
    print(f"saved patching results to {output_path}")
    return total_results


@torch.no_grad()
def run_path_patching_experiment(
    dataset_type: DatasetType = "ioi",
    n_samples: int = 16,
    head_pairs_by_role_pair: Optional[Dict[str, Any]] = None,
    model_name: str = osp.expanduser("~/pretrained-models/open_llama_7b"),
    prompt_type: Optional[Union[str, List[str]]] = None,
    examples_per_template: int = 8,
    device: Optional[Union[str, torch.device]] = None,
    token_positions_to_patch: Optional[List[List[int]]] = None,
    perturbation_mode: Literal["noise", "replace"] = "noise",
    embedding_noise_scale: float = 0.1,
    embedding_noise_seed: int = 7355608,
    # embedding_noise_seed: int = 114514,
    neuron_top_k: int = 800,
    monte_carlo_subset_k: int = 200,
    monte_carlo_num_samples: int = 32,
    monte_carlo_seed: int = 114514,
    subset_seed: int = 1453,
    choose_first_n_samples: bool = True,
) -> Dict[str, Any]:
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if not head_pairs_by_role_pair:
        raise ValueError("head_pairs_by_role_pair must be provided for path patching.")

    if device is None:
        device = DEVICE if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prepend_bos = tokenizer.bos_token is not None

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map=device).to(device)
    model.eval()

    dataset = build_task_dataset(
        tokenizer=tokenizer,
        dataset_type=dataset_type,
        prompt_type=prompt_type,
        examples_per_template=examples_per_template,
        prepend_bos=prepend_bos,
        val=False,
    )

    if token_positions_to_patch is not None and len(token_positions_to_patch) != len(dataset):
        raise ValueError(
            f"token_positions_to_patch must have one entry per dataset item: "
            f"{len(token_positions_to_patch)} != {len(dataset)}"
        )

    n_samples = min(n_samples, len(dataset))
    if choose_first_n_samples:
        subset_indices = list(range(n_samples))
        print(f"selected first {n_samples} samples from a size {len(dataset)} dataset")
    else:
        rng = random.Random(subset_seed)
        subset_indices = sorted(rng.sample(range(len(dataset)), k=n_samples))
        print(
            f"selected random {n_samples} samples from a size {len(dataset)} dataset "
            f"using subset_seed={subset_seed}"
        )
    subset_dataset = _slice_dataset(dataset, subset_indices)

    neuron_frequency_by_pair = defaultdict(lambda: defaultdict(int))
    best_neuron_subsets_by_pair = defaultdict(list)
    for pair_key, pair_spec in head_pairs_by_role_pair.items():
        if "," not in pair_key:
            raise ValueError(
                f"Role pair must look like 'dst,src', got {pair_key!r}"
            )
        if not isinstance(pair_spec, dict):
            raise ValueError(f"Role pair {pair_key!r} must map to a dict, got {type(pair_spec)!r}")
        if "heads" not in pair_spec or "receiver" not in pair_spec:
            raise ValueError(f"Role pair {pair_key!r} must contain `heads` and `receiver`.")
        dst_role, src_role = [part.strip() for part in pair_key.split(",", maxsplit=1)]
        for role in (dst_role, src_role):
            if role not in subset_dataset.word_idx:
                raise ValueError(
                    f"Role {role!r} from pair {pair_key!r} is not available for dataset_type={dataset_type!r}. "
                    f"Available roles: {sorted(subset_dataset.word_idx)}"
                )

        top_heads = [(int(layer_idx), int(head_idx)) for layer_idx, head_idx in pair_spec["heads"]]
        receiver = pair_spec["receiver"]
        role_to_patch = _get_pair_role_to_patch(pair_key, receiver)
        if not top_heads:
            raise ValueError(f"Role pair {pair_key!r} has an empty head list.")

        head_patch_specs = [
            AttentionHeadPatchSpec(
                layer_idx=int(layer_idx),
                head_idx=int(head_idx),
                receiver=receiver,
            )
            for layer_idx, head_idx in top_heads
        ]

        for local_sample_idx in trange(
            len(subset_dataset),
            desc=f"path patching {pair_key} receiver={receiver}",
        ):
            input_ids = subset_dataset.toks[local_sample_idx].long().unsqueeze(0).to(device)
            attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)

            if token_positions_to_patch is not None:
                sample_positions = sorted({int(position) for position in token_positions_to_patch[subset_indices[local_sample_idx]]})
            else:
                sample_positions = [int(subset_dataset.word_idx[role_to_patch][local_sample_idx].item())]

            path_result = run_path_patching_pass(
                model=model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                head_patch_specs=head_patch_specs,
                token_positions_to_patch=[sample_positions],
                perturbation_mode=perturbation_mode,
                embedding_noise_scale=embedding_noise_scale,
                embedding_noise_seed=embedding_noise_seed + subset_indices[local_sample_idx],
                neuron_top_k=neuron_top_k,
                monte_carlo_subset_k=monte_carlo_subset_k,
                monte_carlo_num_samples=monte_carlo_num_samples,
                monte_carlo_seed=monte_carlo_seed + subset_indices[local_sample_idx],
            )
            best_neuron_subset = [
                (int(layer_idx), int(neuron_idx))
                for layer_idx, neuron_idx in path_result["best_neuron_subset"]
            ]
            if len(best_neuron_subset) != monte_carlo_subset_k:
                raise ValueError(
                    f"Inconsistent best_neuron_subset size for pair {pair_key!r}: "
                    f"expected {monte_carlo_subset_k}, got {len(best_neuron_subset)}"
                )
            best_neuron_subsets_by_pair[pair_key].append(
                {
                    "local_sample_idx": int(local_sample_idx),
                    "dataset_idx": int(subset_indices[local_sample_idx]),
                    "best_neuron_subset": best_neuron_subset,
                }
            )
            for neuron_pair in best_neuron_subset:
                neuron_frequency_by_pair[pair_key][neuron_pair] += 1
            trial_average_kls = [
                float(trial["average_kl"])
                for trial in path_result["monte_carlo_trials"]
            ]
            mlp_delta_abs_means = torch.tensor(
                [
                    delta.detach().float().abs().mean().item()
                    for delta in path_result["mlp_activation_deltas"].values()
                ],
                dtype=torch.float32,
            )
            print(
                f"[path_patching] pair={pair_key} sample_idx={local_sample_idx} "
                f"dataset_idx={subset_indices[local_sample_idx]} "
                f"best_average_kl={float(path_result['best_average_kl']):.6f}"
            )
            print(f"[path_patching] trial_average_kls={trial_average_kls}")
            print(
                "[path_patching] mlp_activation_deltas(abs-mean) "
                f"min={mlp_delta_abs_means.min().item():.6f} "
                f"max={mlp_delta_abs_means.max().item():.6f} "
                f"mean={mlp_delta_abs_means.mean().item():.6f}"
            )

    if not best_neuron_subsets_by_pair:
        raise RuntimeError("Path patching did not produce any best_neuron_subset values.")

    result = []
    for pair_key in head_pairs_by_role_pair:
        pair_neuron_frequency = neuron_frequency_by_pair[pair_key]
        if not pair_neuron_frequency:
            raise RuntimeError(f"Path patching did not produce any neurons for pair {pair_key!r}.")
        pair_top_neurons = sorted(
            pair_neuron_frequency.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:monte_carlo_subset_k]
        if len(pair_top_neurons) != monte_carlo_subset_k:
            raise RuntimeError(
                f"Pair {pair_key!r} produced only {len(pair_top_neurons)} unique neurons, "
                f"fewer than monte_carlo_subset_k={monte_carlo_subset_k}."
            )
        result.extend(
            [[layer_idx, neuron_idx] for (layer_idx, neuron_idx), _freq in pair_top_neurons]
        )

    repo_root = Path(__file__).resolve().parents[1]
    output_dir = repo_root / "mechanism_results" / "neurons" / "path_patching"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = _with_model_file_suffix(
        output_dir / f"path_patching_{dataset_type}_{neuron_top_k}-{monte_carlo_num_samples}-{monte_carlo_subset_k}-{n_samples}samples.json",
        model_name,
    )
    best_neuron_subsets_path = output_path.with_suffix(".pkl")
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    with open(best_neuron_subsets_path, "wb") as f:
        pkl.dump(dict(best_neuron_subsets_by_pair), f)
    print(f"saved path patching results to {output_path}")
    print(f"saved per-sample best neuron subsets to {best_neuron_subsets_path}")
    return result


def parse_seed_arg(seed_arg: str) -> List[int]:
    try:
        seeds = [int(seed.strip()) for seed in seed_arg.split(",") if seed.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Seed must be an integer or comma-separated integers, got {seed_arg!r}"
        ) from exc
    if not seeds:
        raise argparse.ArgumentTypeError("Seed list cannot be empty.")
    return seeds


def load_head_pairs_by_role_pair(
    heads_file: Union[str, Path],
    model_name: str = osp.expanduser("~/pretrained-models/open_llama_7b"),
) -> Dict[str, Dict[str, Any]]:
    heads_file = _with_model_file_suffix(heads_file, model_name)
    with open(heads_file, "r") as f:
        raw_head_pairs = json.load(f)
    if not isinstance(raw_head_pairs, dict):
        raise ValueError(f"Expected a dict in {heads_file}, got {type(raw_head_pairs)!r}")
    return raw_head_pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run IOI attention extraction, neuron patching, or path patching.")
    parser.add_argument(
        "command",
        choices=["main", "patch", "neuron_topk", "path_patching", "attention_attribution", "attention_mlp_attribution", "probeless"],
        help="Run `main`, the neuron `patch` experiment, `neuron_topk` analysis, `path_patching`, `attention_attribution`, `attention_mlp_attribution`, or `probeless`.",
    )
    parser.add_argument(
        "--dataset-type",
        choices=["ioi", "fact", "winograd"],
        default="ioi",
        help="Dataset to use for main or patch mode.",
    )
    parser.add_argument(
        "--prompt-type",
        type=str,
        default="ABBA",
        help="Prompt family for IOI dataset construction, e.g. 'BABA' or 'ABBA'. Required when dataset-type is 'ioi'.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=osp.expanduser("~/pretrained-models/open_llama_7b"),
        help="Model path or name. Non-open_llama_7b runs will use `_13b`-suffixed input/output filenames.",
    )
    parser.add_argument(
        "--neuronset-file-name",
        type=str,
        default=None,
        help="neuronset for neuron restoration patching experiments"
    )
    parser.add_argument(
        "--val",
        action="store_true",
        help="Use the held-out validation split for dataset construction.",
    )
    # parser.add_argument(
    #     "--calculate-kl-divergence",
    #     action="store_true",
    #     help="In patch mode, also compute KL(clean || corrupted) and KL(clean || patched).",
    # ) # Always calculate KL-divergences
    parser.add_argument(
        "--seed",
        type=parse_seed_arg,
        default=[1453],
        help="Seed for patch mode, or comma-separated seeds like 114,514,1919,810.",
    )
    parser.add_argument(
        "--random-run",
        action="store_true",
        help="In patch mode, run random-neuron patching only. By default, patch mode runs provided mechanism neurons only.",
    )
    parser.add_argument(
        "--topk-per-sample",
        type=int,
        default=10,
        help="For neuron_topk mode, collect this many top neurons per sample and role.",
    )
    parser.add_argument(
        "--global-topk",
        type=int,
        default=200,
        help="For neuron_topk mode, keep this many neurons after global frequency ranking.",
    )
    parser.add_argument(
        "--balanced-neuron-topk",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For neuron_topk mode, balance the number of selected neurons across layers. Disable to rank by raw frequency across all layers.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help=f"Device to run on, e.g. 'cuda:0' or 'cpu'. Defaults to {DEVICE!r} when CUDA is available, otherwise 'cpu'.",
    )
    parser.add_argument(
        "--use-attention-attribution",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="For main mode, use attention-times-gradient scores instead of raw attention when computing attention recall.",
    )
    parser.add_argument(
        "--path-patching-samples",
        type=int,
        default=16,
        help="For path_patching mode, number of training samples to evaluate.",
    )
    parser.add_argument(
        "--path-patching-heads-file",
        default=None,
        help="For path_patching mode, JSON file mapping role-pair keys like 'end,S2' to dicts like {'receiver': 'k', 'heads': [[layer, head], ...]}.",
    )
    parser.add_argument(
        "--path-patching-neuron-topk",
        type=int,
        default=800,
        help="For path_patching mode, number of embedding-facing neuron candidates to rank before Monte Carlo subset selection.",
    )
    parser.add_argument(
        "--path-patching-subset-k",
        type=int,
        default=200,
        help="For path_patching mode, number of neurons to include in each Monte Carlo subset.",
    )
    parser.add_argument(
        "--path-patching-mc-samples",
        type=int,
        default=32,
        help="For path_patching mode, number of Monte Carlo neuron subsets to try per sample.",
    )
    parser.add_argument(
        "--attention-attribution-topk",
        type=int,
        default=100,
        help="For attention_attribution mode, keep the top-k attention-attribution entries per sample before converting to dst-src token pairs.",
    )
    parser.add_argument(
        "--attention-attribution-samples",
        type=int,
        default=-1,
        help="For attention_attribution mode, number of samples to process. Use -1 for the full dataset.",
    )
    parser.add_argument(
        "--attention-mlp-heads-file",
        default=None,
        help="For attention_mlp_attribution mode, JSON file mapping role-pair keys like 'end,S2' to dicts like {'receiver': 'k', 'heads': [[layer, head], ...]}.",
    )
    parser.add_argument(
        "--attention-mlp-topk",
        type=int,
        default=200,
        help="For attention_mlp_attribution mode, number of top neurons to keep per role pair from the mean attribution vector.",
    )
    parser.add_argument(
        "--attention-mlp-samples",
        type=int,
        default=-1,
        help="For attention_mlp_attribution mode, number of samples to process. Use -1 for the full dataset.",
    )
    parser.add_argument(
        "--probeless-topk",
        type=int,
        default=200,
        help="For probeless mode, number of top neurons to keep per role from the role-vs-other mean activation difference.",
    )
    parser.add_argument(
        "--probeless-samples",
        type=int,
        default=-1,
        help="For probeless mode, number of samples to process. Use -1 for the full dataset.",
    )
    parser.add_argument(
        "--probeless-heads-file",
        default=None,
        help="For probeless mode, optional JSON file mapping role-pair keys like 'end,S2' to dicts like {'receiver': 'k', 'heads': [[layer, head], ...]}. If provided, each role only ranks neurons from layers before the maximum attention-head layer associated with that role.",
    )
    args = parser.parse_args()

    if args.command == "main":
        main(
            dataset_type=args.dataset_type,
            prompt_type=args.prompt_type,
            val=args.val,
            device=args.device,
            use_attention_attribution=args.use_attention_attribution,
            model_name=args.model_name,
        )
    elif args.command == "patch":
        run_patch_experiment(
            seeds=args.seed,
            dataset_type=args.dataset_type,
            prompt_type=args.prompt_type,
            val=True,
            device=args.device,
            random_run=args.random_run,
            neuronset_file_name=args.neuronset_file_name,
            model_name=args.model_name,
        )
    elif args.command == "neuron_topk":
        neuron_topk(
            dataset_type=args.dataset_type,
            prompt_type=args.prompt_type,
            topk_per_sample=args.topk_per_sample,
            global_topk=args.global_topk,
            balanced=args.balanced_neuron_topk,
            val=args.val,
            device=args.device,
            model_name=args.model_name,
        )
    elif args.command == "path_patching":
        if args.path_patching_heads_file is None:
            raise ValueError("--path-patching-heads-file is required for path_patching mode.")
        run_path_patching_experiment(
            dataset_type=args.dataset_type,
            prompt_type=args.prompt_type,
            n_samples=args.path_patching_samples,
            head_pairs_by_role_pair=load_head_pairs_by_role_pair(args.path_patching_heads_file, args.model_name),
            neuron_top_k=args.path_patching_neuron_topk,
            monte_carlo_subset_k=args.path_patching_subset_k,
            monte_carlo_num_samples=args.path_patching_mc_samples,
            device=args.device,
            model_name=args.model_name,
        )
    elif args.command == "attention_attribution":
        attention_attribution(
            dataset_type=args.dataset_type,
            prompt_type=args.prompt_type,
            topk=args.attention_attribution_topk,
            n_samples=args.attention_attribution_samples,
            val=args.val,
            device=args.device,
            model_name=args.model_name,
        )
    elif args.command == "attention_mlp_attribution":
        if args.attention_mlp_heads_file is None:
            raise ValueError("--attention-mlp-heads-file is required for attention_mlp_attribution mode.")
        run_attention_mlp_attribution_experiment(
            dataset_type=args.dataset_type,
            prompt_type=args.prompt_type,
            n_samples=args.attention_mlp_samples,
            head_pairs_by_role_pair=load_head_pairs_by_role_pair(args.attention_mlp_heads_file, args.model_name),
            topk=args.attention_mlp_topk,
            val=args.val,
            device=args.device,
            model_name=args.model_name,
        )
    elif args.command == "probeless":
        probeless(
            dataset_type=args.dataset_type,
            prompt_type=args.prompt_type,
            topk=args.probeless_topk,
            n_samples=args.probeless_samples,
            head_pairs_by_role_pair=(
                load_head_pairs_by_role_pair(args.probeless_heads_file, args.model_name)
                if args.probeless_heads_file is not None
                else None
            ),
            val=args.val,
            device=args.device,
            model_name=args.model_name,
        )
