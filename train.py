"""
Autoresearch pretraining script. Single-GPU, single-file.
Cherry-picked and simplified from nanochat.
Usage:
    uv run train.py
    uv run train.py --suite
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import argparse
import gc
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap

from kernels import get_kernel

from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, make_dataloader

cap = torch.cuda.get_device_capability()
# varunneal's FA3 is Hopper only, use kernels-community on non-Hopper GPUs
repo = "varunneal/flash-attention-3" if cap == (9, 0) else "kernels-community/flash-attn3"
fa3 = get_kernel(repo).flash_attn_interface

DEVICE = torch.device("cuda")
AUTOCAST_DTYPE = torch.bfloat16
H100_BF16_PEAK_FLOPS = 989.5e12
ATTN_PAIR_NAMES = ("Q-K", "Q-V", "K-V")
SIMILARITY_FAMILIES = ("attn_q", "attn_k", "attn_v", "attn_proj", "mlp_cfc", "mlp_cproj")


# ---------------------------------------------------------------------------
# GPT model
# ---------------------------------------------------------------------------


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"
    sharing_plan: dict[str, str] | None = None


@dataclass
class ExperimentSpec:
    name: str
    description: str
    sharing_plan: dict[str, str] | None = None
    collect_similarity: bool = False
    rationale: dict[str, object] | None = None


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


def has_ve(layer_idx, n_layer):
    """Returns True if layer should have Value Embedding (alternating, last always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


def get_plot_style():
    background = "#f5efe6"
    panel = "#fffaf4"
    text = "#2b2118"
    grid = "#d8ccbc"
    pair_colors = ["#1f6f78", "#c77d1f", "#9c3d54"]
    line_colors = ["#1f6f78", "#c77d1f", "#9c3d54", "#5b8c5a", "#7b5ea7", "#b44b78", "#355070"]
    final_cmap = LinearSegmentedColormap.from_list(
        "qkv_final",
        ["#214b6b", "#72a6c7", "#fffaf4", "#f0b365", "#b23a48"],
    )
    return {
        "background": background,
        "panel": panel,
        "text": text,
        "grid": grid,
        "pair_colors": pair_colors,
        "line_colors": line_colors,
        "final_cmap": final_cmap,
    }


def style_axes(ax, style):
    ax.set_facecolor(style["panel"])
    ax.grid(color=style["grid"], linewidth=0.8, alpha=0.55)
    ax.tick_params(colors=style["text"], labelsize=10)
    for spine in ax.spines.values():
        spine.set_color("#c6b8a6")
        spine.set_linewidth(1.0)
    ax.title.set_color(style["text"])
    ax.xaxis.label.set_color(style["text"])
    ax.yaxis.label.set_color(style["text"])


def json_dump(path, payload):
    def default(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")

    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=default))


def sanitize_name(name):
    clean = []
    for ch in name.lower():
        clean.append(ch if ch.isalnum() else "_")
    return "".join(clean).strip("_")


def linear_cka(features_a, features_b):
    x = features_a.float()
    y = features_b.float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    cross_cov = x.mT @ y
    auto_x = x.mT @ x
    auto_y = y.mT @ y
    numerator = cross_cov.square().sum()
    denominator = auto_x.square().sum().sqrt() * auto_y.square().sum().sqrt()
    return (numerator / denominator.clamp_min(1e-12)).item()


def cosine_similarity_flat(weight_a, weight_b):
    a = weight_a.detach().float().reshape(-1).cpu()
    b = weight_b.detach().float().reshape(-1).cpu()
    denom = a.norm() * b.norm()
    if denom <= 0:
        return 0.0
    return float(torch.dot(a, b) / denom)


def normalize_cosine_similarity(value):
    return 0.5 * (value + 1.0)


def sharing_plan_to_json(sharing_plan):
    return dict(sorted((sharing_plan or {}).items()))


def sharing_summary(sharing_plan):
    if not sharing_plan:
        return "none"
    return ", ".join(f"{dst}<={src}" for dst, src in sorted(sharing_plan.items()))


def component_shape(config, component_name):
    family, _ = component_name.rsplit("_", 1)
    head_dim = config.n_embd // config.n_head
    if family == "attn_q":
        return (config.n_head * head_dim, config.n_embd)
    if family in {"attn_k", "attn_v"}:
        return (config.n_kv_head * head_dim, config.n_embd)
    if family == "attn_proj":
        return (config.n_embd, config.n_embd)
    if family == "mlp_cfc":
        return (4 * config.n_embd, config.n_embd)
    if family == "mlp_cproj":
        return (config.n_embd, 4 * config.n_embd)
    raise ValueError(f"Unknown component: {component_name}")


def resolve_sharing_root(component_name, sharing_plan):
    current = component_name
    visited = set()
    while sharing_plan and current in sharing_plan:
        if current in visited:
            raise ValueError(f"Cycle detected in sharing plan at {current}")
        visited.add(current)
        current = sharing_plan[current]
    return current


def validate_sharing_plan(config):
    sharing_plan = config.sharing_plan or {}
    allowed = set()
    for layer_idx in range(config.n_layer):
        allowed.update({
            f"attn_q_{layer_idx}",
            f"attn_k_{layer_idx}",
            f"attn_v_{layer_idx}",
            f"attn_proj_{layer_idx}",
            f"mlp_cfc_{layer_idx}",
            f"mlp_cproj_{layer_idx}",
        })
    for dst, src in sharing_plan.items():
        if dst not in allowed or src not in allowed:
            raise ValueError(f"Invalid sharing plan entry: {dst}<={src}")
        if dst == src:
            raise ValueError(f"Self-sharing entry is not allowed: {dst}")
        if component_shape(config, dst) != component_shape(config, src):
            raise ValueError(f"Incompatible sharing shapes for {dst}<={src}")
        resolve_sharing_root(dst, sharing_plan)


class ActivationRecorder:
    def __init__(self, max_samples, num_batches):
        self.max_samples = max_samples
        self.per_forward_limit = max(1, math.ceil(max_samples / max(num_batches, 1)))
        self.buffers = {}
        self.counts = {}

    def capture(self, name, tensor):
        if tensor is None:
            return
        if name not in self.buffers:
            self.buffers[name] = []
            self.counts[name] = 0
        remaining = self.max_samples - self.counts[name]
        if remaining <= 0:
            return
        flattened = tensor.detach().float().reshape(-1, tensor.shape[-1]).cpu()
        keep = min(remaining, self.per_forward_limit)
        if flattened.shape[0] > keep:
            stride = max(1, flattened.shape[0] // keep)
            flattened = flattened[::stride][:keep]
        self.buffers[name].append(flattened)
        self.counts[name] += flattened.shape[0]

    def finalize(self, expected_names):
        activations = {}
        for name in expected_names:
            chunks = self.buffers.get(name, [])
            if not chunks:
                raise RuntimeError(f"No activations collected for {name}")
            activations[name] = torch.cat(chunks, dim=0)
        return activations


@torch.no_grad()
def collect_component_cka_activations(model, tokenizer, batch_size, num_batches, max_samples):
    expected_names = []
    for layer_idx in range(len(model.transformer.h)):
        expected_names.extend([
            f"attn_q_{layer_idx}",
            f"attn_k_{layer_idx}",
            f"attn_v_{layer_idx}",
            f"attn_proj_{layer_idx}",
            f"mlp_cfc_{layer_idx}",
            f"mlp_cproj_{layer_idx}",
        ])
    recorder = ActivationRecorder(max_samples=max_samples, num_batches=num_batches)
    was_training = model.training
    model.eval()
    for block in model.transformer.h:
        block.attn.activation_recorder = recorder
        block.mlp.activation_recorder = recorder
    val_loader = make_dataloader(tokenizer, batch_size, MAX_SEQ_LEN, "val")
    try:
        with torch.amp.autocast(device_type="cuda", dtype=AUTOCAST_DTYPE):
            for _ in range(num_batches):
                x, _, _ = next(val_loader)
                model(x)
    finally:
        for block in model.transformer.h:
            block.attn.activation_recorder = None
            block.mlp.activation_recorder = None
        if was_training:
            model.train()
    return recorder.finalize(expected_names)


def collect_activation_similarity_snapshot(model, tokenizer, batch_size, num_batches, max_samples):
    activations = collect_component_cka_activations(model, tokenizer, batch_size, num_batches, max_samples)
    layers = list(range(len(model.transformer.h)))
    within_values = []
    for layer_idx in layers:
        q = activations[f"attn_q_{layer_idx}"]
        k = activations[f"attn_k_{layer_idx}"]
        v = activations[f"attn_v_{layer_idx}"]
        within_values.append([
            linear_cka(q, k),
            linear_cka(q, v),
            linear_cka(k, v),
        ])
    family_values = {}
    for family in SIMILARITY_FAMILIES:
        values = np.zeros((len(layers), len(layers)), dtype=np.float32)
        for i in layers:
            for j in layers:
                values[i, j] = linear_cka(activations[f"{family}_{i}"], activations[f"{family}_{j}"])
        family_values[family] = values
    return {
        "layers": layers,
        "pair_names": list(ATTN_PAIR_NAMES),
        "within_attention": np.asarray(within_values, dtype=np.float32),
        "families": family_values,
        "num_batches": num_batches,
        "max_samples": max_samples,
    }


def collect_weight_similarity_snapshot(model):
    layers = list(range(len(model.transformer.h)))
    within_values = []
    for layer_idx in layers:
        block = model.transformer.h[layer_idx]
        within_values.append([
            cosine_similarity_flat(block.attn.c_q.weight, block.attn.c_k.weight),
            cosine_similarity_flat(block.attn.c_q.weight, block.attn.c_v.weight),
            cosine_similarity_flat(block.attn.c_k.weight, block.attn.c_v.weight),
        ])
    family_getters = {
        "attn_q": lambda block: block.attn.c_q.weight,
        "attn_k": lambda block: block.attn.c_k.weight,
        "attn_v": lambda block: block.attn.c_v.weight,
        "attn_proj": lambda block: block.attn.c_proj.weight,
        "mlp_cfc": lambda block: block.mlp.c_fc.weight,
        "mlp_cproj": lambda block: block.mlp.c_proj.weight,
    }
    family_values = {}
    for family, getter in family_getters.items():
        values = np.zeros((len(layers), len(layers)), dtype=np.float32)
        for i in layers:
            for j in layers:
                values[i, j] = cosine_similarity_flat(getter(model.transformer.h[i]), getter(model.transformer.h[j]))
        family_values[family] = values
    return {
        "layers": layers,
        "pair_names": list(ATTN_PAIR_NAMES),
        "within_attention": np.asarray(within_values, dtype=np.float32),
        "families": family_values,
    }


def plot_attention_pair_summary(output_dir, values, layers, pair_names, title_prefix, value_label, filename_prefix, value_range):
    output_dir.mkdir(parents=True, exist_ok=True)
    style = get_plot_style()
    background = style["background"]
    panel = style["panel"]
    text = style["text"]
    pair_colors = style["pair_colors"]
    vmin, vmax = value_range

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    fig.patch.set_facecolor(background)
    style_axes(ax, style)
    heatmap = ax.imshow(values, aspect="auto", cmap=style["final_cmap"], vmin=vmin, vmax=vmax)
    ax.set_title(f"{title_prefix} by attention layer", fontsize=15, pad=14, weight="bold")
    ax.set_xlabel("Component pair")
    ax.set_ylabel("Attention layer")
    ax.set_xticks(np.arange(len(pair_names)), pair_names)
    ax.set_yticks(np.arange(len(layers)), [f"L{layer}" for layer in layers])
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=panel if value > (vmin + vmax) / 2 else text,
                fontsize=10,
                weight="bold",
            )
    cbar = fig.colorbar(heatmap, ax=ax, shrink=0.92, pad=0.02)
    cbar.set_label(value_label, color=text)
    cbar.ax.tick_params(colors=text)
    cbar.outline.set_edgecolor("#c6b8a6")
    fig.savefig(output_dir / f"{filename_prefix}_heatmap.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 6), constrained_layout=True)
    fig.patch.set_facecolor(background)
    style_axes(ax, style)
    for pair_idx, pair_name in enumerate(pair_names):
        ax.plot(
            layers,
            values[:, pair_idx],
            marker="o",
            markersize=8,
            linewidth=2.8,
            color=pair_colors[pair_idx],
            label=pair_name,
        )
        ax.fill_between(layers, values[:, pair_idx], vmin, color=pair_colors[pair_idx], alpha=0.08)
    ax.set_title(title_prefix, fontsize=15, pad=14, weight="bold")
    ax.set_xlabel("Attention layer")
    ax.set_ylabel(value_label)
    ax.set_xticks(layers)
    ax.set_ylim(vmin, vmax)
    legend = ax.legend(frameon=True, facecolor=panel, edgecolor="#c6b8a6")
    for label in legend.get_texts():
        label.set_color(text)
    fig.savefig(output_dir / f"{filename_prefix}_lines.png", dpi=220)
    plt.close(fig)


def plot_family_heatmaps(output_dir, matrices, title_prefix, value_label, filename, value_range):
    output_dir.mkdir(parents=True, exist_ok=True)
    style = get_plot_style()
    background = style["background"]
    text = style["text"]
    panel = style["panel"]
    family_titles = {
        "attn_q": "Attention Q",
        "attn_k": "Attention K",
        "attn_v": "Attention V",
        "attn_proj": "Attention out proj",
        "mlp_cfc": "MLP c_fc",
        "mlp_cproj": "MLP c_proj",
    }
    labels = list(next(iter(matrices.values())).shape[0] for _ in range(1))
    del labels
    families = list(matrices.keys())
    ncols = 2
    nrows = math.ceil(len(families) / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 5 * nrows), constrained_layout=True)
    fig.patch.set_facecolor(background)
    axes = np.atleast_1d(axes).reshape(nrows, ncols)
    last_heatmap = None
    for ax in axes.ravel():
        ax.set_visible(False)
    for idx, family in enumerate(families):
        ax = axes[idx // ncols, idx % ncols]
        ax.set_visible(True)
        style_axes(ax, style)
        values = matrices[family]
        layers = np.arange(values.shape[0])
        last_heatmap = ax.imshow(values, cmap=style["final_cmap"], vmin=value_range[0], vmax=value_range[1])
        tick_labels = [f"L{layer}" for layer in layers]
        ax.set_xticks(layers, tick_labels, rotation=45, ha="right")
        ax.set_yticks(layers, tick_labels)
        ax.set_title(f"{title_prefix}: {family_titles[family]}", fontsize=13, pad=10, weight="bold")
        for row in range(values.shape[0]):
            for col in range(values.shape[1]):
                if row <= col:
                    value = values[row, col]
                    ax.text(
                        col,
                        row,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        color=panel if value > (value_range[0] + value_range[1]) / 2 else text,
                        fontsize=8,
                        weight="bold",
                    )
    if last_heatmap is not None:
        cbar = fig.colorbar(last_heatmap, ax=axes.ravel().tolist(), shrink=0.94, pad=0.01)
        cbar.set_label(value_label, color=text)
        cbar.ax.tick_params(colors=text)
        cbar.outline.set_edgecolor("#c6b8a6")
    fig.savefig(output_dir / filename, dpi=220)
    plt.close(fig)


def save_similarity_snapshot(run_dir, prefix, snapshot):
    json_payload = {
        "layers": snapshot["layers"],
        "pair_names": snapshot["pair_names"],
        "within_attention": np.asarray(snapshot["within_attention"]).tolist(),
        "families": {family: np.asarray(values).tolist() for family, values in snapshot["families"].items()},
    }
    if "num_batches" in snapshot:
        json_payload["num_batches"] = snapshot["num_batches"]
        json_payload["max_samples"] = snapshot["max_samples"]
    json_dump(run_dir / f"{prefix}_similarity.json", json_payload)
    savez_payload = {
        "layers": np.asarray(snapshot["layers"], dtype=np.int32),
        "within_attention": np.asarray(snapshot["within_attention"], dtype=np.float32),
        "pair_names": np.asarray(snapshot["pair_names"]),
    }
    for family, values in snapshot["families"].items():
        savez_payload[family] = np.asarray(values, dtype=np.float32)
    if "num_batches" in snapshot:
        savez_payload["num_batches"] = np.asarray([snapshot["num_batches"]], dtype=np.int32)
        savez_payload["max_samples"] = np.asarray([snapshot["max_samples"]], dtype=np.int32)
    np.savez_compressed(run_dir / f"{prefix}_similarity.npz", **savez_payload)


def plot_single_training_curve(run_dir, history, experiment_name):
    if not history["step"]:
        return
    style = get_plot_style()
    background = style["background"]
    text = style["text"]
    x_values = [history["step"], history["training_seconds"]]
    x_labels = ["Step", "Training seconds"]
    filenames = ["training_loss_vs_step.png", "training_loss_vs_time.png"]
    for x_value, x_label, filename in zip(x_values, x_labels, filenames):
        fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
        fig.patch.set_facecolor(background)
        style_axes(ax, style)
        ax.plot(x_value, history["loss"], color="#c77d1f", alpha=0.35, linewidth=1.4, label="raw loss")
        ax.plot(x_value, history["smooth_loss"], color="#1f6f78", linewidth=2.4, label="EMA loss")
        ax.set_title(f"{experiment_name}: training loss", fontsize=13, pad=10, weight="bold")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Loss")
        legend = ax.legend(frameon=True, facecolor=style["panel"], edgecolor="#c6b8a6")
        for label in legend.get_texts():
            label.set_color(text)
        fig.savefig(run_dir / filename, dpi=220)
        plt.close(fig)


def run_final_analysis(model, tokenizer, run_dir, batch_size, collect_similarity):
    run_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    val_loss = evaluate_validation_loss(model, tokenizer, batch_size)
    activation_similarity = None
    weight_similarity = None
    if collect_similarity:
        activation_similarity = collect_activation_similarity_snapshot(
            model,
            tokenizer,
            batch_size,
            num_batches=CKA_ANALYSIS_BATCHES,
            max_samples=CKA_MAX_SAMPLES,
        )
        weight_similarity = collect_weight_similarity_snapshot(model)
        plot_attention_pair_summary(
            run_dir,
            activation_similarity["within_attention"],
            np.asarray(activation_similarity["layers"]),
            activation_similarity["pair_names"],
            title_prefix="Attention Q/K/V activation linear CKA",
            value_label="Linear CKA",
            filename_prefix="attention_activation_cka",
            value_range=(0.0, 1.0),
        )
        plot_family_heatmaps(
            run_dir,
            activation_similarity["families"],
            title_prefix="Activation linear CKA",
            value_label="Linear CKA",
            filename="activation_family_cka_heatmaps.png",
            value_range=(0.0, 1.0),
        )
        plot_attention_pair_summary(
            run_dir,
            weight_similarity["within_attention"],
            np.asarray(weight_similarity["layers"]),
            weight_similarity["pair_names"],
            title_prefix="Attention Q/K/V weight cosine similarity",
            value_label="Cosine similarity",
            filename_prefix="attention_weight_cosine",
            value_range=(-1.0, 1.0),
        )
        plot_family_heatmaps(
            run_dir,
            weight_similarity["families"],
            title_prefix="Weight cosine similarity",
            value_label="Cosine similarity",
            filename="weight_family_cosine_heatmaps.png",
            value_range=(-1.0, 1.0),
        )
        save_similarity_snapshot(run_dir, "activation", activation_similarity)
        save_similarity_snapshot(run_dir, "weight", weight_similarity)
    return val_loss, activation_similarity, weight_similarity


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx, c_q, c_k, c_v, c_proj):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = c_q
        self.c_k = c_k
        self.c_v = c_v
        self.c_proj = c_proj
        self.activation_recorder = None
        self.ve_gate_channels = 32
        self.ve_gate = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None

    def forward(self, x, ve, cos_sin, window_size):
        B, T, _ = x.size()
        q_linear = self.c_q(x)
        k_linear = self.c_k(x)
        v_linear = self.c_v(x)
        if self.activation_recorder is not None:
            self.activation_recorder.capture(f"attn_q_{self.layer_idx}", q_linear)
            self.activation_recorder.capture(f"attn_k_{self.layer_idx}", k_linear)
            self.activation_recorder.capture(f"attn_v_{self.layer_idx}", v_linear)
        q = q_linear.view(B, T, self.n_head, self.head_dim)
        k = k_linear.view(B, T, self.n_kv_head, self.head_dim)
        v = v_linear.view(B, T, self.n_kv_head, self.head_dim)

        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve

        cos, sin = cos_sin
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        q = norm(q)
        k = norm(k)
        y = fa3.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        y = y.contiguous().view(B, T, -1)
        y = self.c_proj(y)
        if self.activation_recorder is not None:
            self.activation_recorder.capture(f"attn_proj_{self.layer_idx}", y)
        return y


class MLP(nn.Module):
    def __init__(self, config, layer_idx, c_fc, c_proj):
        super().__init__()
        self.layer_idx = layer_idx
        self.c_fc = c_fc
        self.c_proj = c_proj
        self.activation_recorder = None

    def forward(self, x):
        fc = self.c_fc(x)
        if self.activation_recorder is not None:
            self.activation_recorder.capture(f"mlp_cfc_{self.layer_idx}", fc)
        x = F.relu(fc).square()
        x = self.c_proj(x)
        if self.activation_recorder is not None:
            self.activation_recorder.capture(f"mlp_cproj_{self.layer_idx}", x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx, c_q, c_k, c_v, c_proj, mlp_c_fc, mlp_c_proj):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx, c_q, c_k, c_v, c_proj)
        self.mlp = MLP(config, layer_idx, mlp_c_fc, mlp_c_proj)

    def forward(self, x, ve, cos_sin, window_size):
        x = x + self.attn(norm(x), ve, cos_sin, window_size)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        validate_sharing_plan(config)
        self.config = config
        self.sharing_plan = config.sharing_plan or {}
        self.window_sizes = self._compute_window_sizes(config)
        self.shared_linears = {}
        blocks = []
        for layer_idx in range(config.n_layer):
            blocks.append(Block(
                config,
                layer_idx,
                c_q=self._get_or_create_linear(f"attn_q_{layer_idx}"),
                c_k=self._get_or_create_linear(f"attn_k_{layer_idx}"),
                c_v=self._get_or_create_linear(f"attn_v_{layer_idx}"),
                c_proj=self._get_or_create_linear(f"attn_proj_{layer_idx}"),
                mlp_c_fc=self._get_or_create_linear(f"mlp_cfc_{layer_idx}"),
                mlp_c_proj=self._get_or_create_linear(f"mlp_cproj_{layer_idx}"),
            ))
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
            "h": nn.ModuleList(blocks),
        })
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict({
            str(i): nn.Embedding(config.vocab_size, kv_dim)
            for i in range(config.n_layer) if has_ve(i, config.n_layer)
        })
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def _get_or_create_linear(self, component_name):
        root_name = resolve_sharing_root(component_name, self.sharing_plan)
        if root_name not in self.shared_linears:
            out_features, in_features = component_shape(self.config, root_name)
            self.shared_linears[root_name] = nn.Linear(in_features, out_features, bias=False)
        return self.shared_linears[root_name]

    @torch.no_grad()
    def init_weights(self):
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        n_embd = self.config.n_embd
        scale = 3**0.5 * n_embd**-0.5
        seen = set()

        def maybe_init(weight, init_kind):
            if id(weight) in seen:
                return
            seen.add(id(weight))
            if init_kind == "uniform":
                torch.nn.init.uniform_(weight, -scale, scale)
            elif init_kind == "zeros":
                torch.nn.init.zeros_(weight)
            else:
                raise ValueError(f"Unknown init kind: {init_kind}")

        for block in self.transformer.h:
            maybe_init(block.attn.c_q.weight, "uniform")
            maybe_init(block.attn.c_k.weight, "uniform")
            maybe_init(block.attn.c_v.weight, "uniform")
            maybe_init(block.attn.c_proj.weight, "zeros")
            maybe_init(block.mlp.c_fc.weight, "uniform")
            maybe_init(block.mlp.c_proj.weight, "zeros")
        self.resid_lambdas.fill_(1.0)
        self.x0_lambdas.fill_(0.1)
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -scale, scale)
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.zeros_(block.attn.ve_gate.weight)
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin
        self.transformer.wte.to(dtype=AUTOCAST_DTYPE)
        for ve in self.value_embeds.values():
            ve.to(dtype=AUTOCAST_DTYPE)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        if device is None:
            device = self.transformer.wte.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos = cos.to(dtype=AUTOCAST_DTYPE)[None, :, None, :]
        sin = sin.to(dtype=AUTOCAST_DTYPE)[None, :, None, :]
        return cos, sin

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern)
        long_window = config.sequence_len
        short_window = long_window // 2
        char_to_window = {"L": (long_window, 0), "S": (short_window, 0)}
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def estimate_flops(self):
        # Count logical layer applications, not just unique Parameter objects.
        # With weight sharing, a single matrix can still be used multiple times
        # in the forward/backward pass, so unique-param counting underestimates
        # compute and makes MFU incomparable across runs.
        transformer_matrix_numel = 0
        for block in self.transformer.h:
            transformer_matrix_numel += (
                block.attn.c_q.weight.numel()
                + block.attn.c_k.weight.numel()
                + block.attn.c_v.weight.numel()
                + block.attn.c_proj.weight.numel()
                + block.mlp.c_fc.weight.numel()
                + block.mlp.c_proj.weight.numel()
            )
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        t = self.config.sequence_len
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]
            effective_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * effective_seq
        return 6 * transformer_matrix_numel + attn_flops

    def num_scaling_params(self):
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel()
        total = wte + value_embeds + lm_head + transformer_matrices + scalars
        return {
            "wte": wte,
            "value_embeds": value_embeds,
            "lm_head": lm_head,
            "transformer_matrices": transformer_matrices,
            "scalars": scalars,
            "total": total,
        }

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02,
                        weight_decay=0.0, adam_betas=(0.8, 0.95), scalar_lr=0.5):
        model_dim = self.config.n_embd
        matrix_params = list(self.transformer.h.parameters())
        value_embeds_params = list(self.value_embeds.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        assert len(list(self.parameters())) == (
            len(matrix_params)
            + len(embedding_params)
            + len(lm_head_params)
            + len(value_embeds_params)
            + len(resid_params)
            + len(x0_params)
        )
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print(f"Scaling AdamW LRs by 1/sqrt({model_dim}/768) = {dmodel_lr_scale:.6f}")
        param_groups = [
            dict(kind="adamw", params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=value_embeds_params, lr=embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=resid_params, lr=scalar_lr * 0.01, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind="muon",
                params=group_params,
                lr=matrix_lr,
                momentum=0.95,
                ns_steps=5,
                beta2=0.95,
                weight_decay=weight_decay,
            ))
        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def forward(self, idx, targets=None, reduction="mean"):
        _, T = idx.size()
        assert T <= self.cos.size(1)
        cos_sin = self.cos[:, :T], self.sin[:, :T]

        x = self.transformer.wte(idx)
        x = norm(x)
        x0 = x
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i])
        x = norm(x)

        softcap = 15
        logits = self.lm_head(x)
        logits = logits.float()
        logits = softcap * torch.tanh(logits / softcap)
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
                reduction=reduction,
            )
            return loss
        return logits


# ---------------------------------------------------------------------------
# Optimizer (MuonAdamW, single GPU only)
# ---------------------------------------------------------------------------

polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    p.mul_(1 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p.add_(exp_avg / denom, alpha=-step_size)


@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
                    momentum_t, lr_t, wd_t, beta2_t, ns_steps, red_dim):
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)
    x = g.to(dtype=AUTOCAST_DTYPE)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = x.mT @ x
            B = b * A + c * (A @ A)
            x = a * x + x @ B
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = x @ x.mT
            B = b * A + c * (A @ A)
            x = a * x + B @ x
    g = x
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


class MuonAdamW(torch.optim.Optimizer):
    """Combined optimizer: Muon for 2D matrix params, AdamW for others."""

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def _step_adamw(self, group):
        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            self._adamw_step_t.fill_(state["step"])
            self._adamw_lr_t.fill_(group["lr"])
            self._adamw_beta1_t.fill_(group["betas"][0])
            self._adamw_beta2_t.fill_(group["betas"][1])
            self._adamw_eps_t.fill_(group["eps"])
            self._adamw_wd_t.fill_(group["weight_decay"])
            adamw_step_fused(
                p,
                grad,
                state["exp_avg"],
                state["exp_avg_sq"],
                self._adamw_step_t,
                self._adamw_lr_t,
                self._adamw_beta1_t,
                self._adamw_beta2_t,
                self._adamw_eps_t,
                self._adamw_wd_t,
            )

    def _step_muon(self, group):
        params = group["params"]
        if not params:
            return
        p = params[0]
        state = self.state[p]
        num_params = len(params)
        shape, device, dtype = p.shape, p.device, p.dtype
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(num_params, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            state_shape = (num_params, shape[-2], 1) if shape[-2] >= shape[-1] else (num_params, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        stacked_grads = torch.stack([param.grad for param in params])
        stacked_params = torch.stack(params)
        self._muon_momentum_t.fill_(group["momentum"])
        self._muon_beta2_t.fill_(group["beta2"] if group["beta2"] is not None else 0.0)
        self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
        self._muon_wd_t.fill_(group["weight_decay"])
        muon_step_fused(
            stacked_grads,
            stacked_params,
            state["momentum_buffer"],
            state["second_momentum_buffer"],
            self._muon_momentum_t,
            self._muon_lr_t,
            self._muon_wd_t,
            self._muon_beta2_t,
            group["ns_steps"],
            red_dim,
        )
        torch._foreach_copy_(params, list(stacked_params.unbind(0)))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group["kind"] == "adamw":
                self._step_adamw(group)
            elif group["kind"] == "muon":
                self._step_muon(group)


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

# Model architecture
ASPECT_RATIO = 64
HEAD_DIM = 128
WINDOW_PATTERN = "SSSL"

# Optimization
TOTAL_BATCH_SIZE = 2**14
EMBEDDING_LR = 0.6
UNEMBEDDING_LR = 0.004
MATRIX_LR = 0.04
SCALAR_LR = 0.5
WEIGHT_DECAY = 0.2
ADAM_BETAS = (0.8, 0.95)
WARMUP_RATIO = 0.0
WARMDOWN_RATIO = 0.5
FINAL_LR_FRAC = 0.0

# Model size
DEPTH = 8
DEVICE_BATCH_SIZE = 8
MAX_STEPS = 8000
CKA_ANALYSIS_BATCHES = 4
CKA_MAX_SAMPLES = 4096
DEFAULT_TRAINING_BUDGET_SECONDS = 180.0
DEFAULT_MAX_WALLCLOCK_SECONDS = 210.0
DEFAULT_NUM_EXPERIMENTS = 6
DEFAULT_WARMUP_STEPS = 10
VAL_LOSS_EVAL_TOKENS = 524288


def get_lr_multiplier(progress):
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    if progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    cooldown = (1.0 - progress) / WARMDOWN_RATIO
    return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC


def get_muon_momentum(step):
    frac = min(step / 300, 1.0)
    return (1 - frac) * 0.85 + frac * 0.95


def get_weight_decay(progress):
    return WEIGHT_DECAY * (1 - progress)


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def clone_state_dict_to_cpu(module):
    return {name: tensor.detach().cpu().clone() for name, tensor in module.state_dict().items()}


def setup_experiment_optimizer(model):
    return model.setup_optimizer(
        unembedding_lr=UNEMBEDDING_LR,
        embedding_lr=EMBEDDING_LR,
        scalar_lr=SCALAR_LR,
        adam_betas=ADAM_BETAS,
        matrix_lr=MATRIX_LR,
        weight_decay=WEIGHT_DECAY,
    )


def execute_training_step(compiled_model, optimizer, train_loader, x, y, grad_accum_steps, progress, step):
    epoch = None
    for _ in range(grad_accum_steps):
        with torch.amp.autocast(device_type="cuda", dtype=AUTOCAST_DTYPE):
            loss = compiled_model(x, y)
        train_loss = loss.detach()
        loss = loss / grad_accum_steps
        loss.backward()
        x, y, epoch = next(train_loader)

    lrm = get_lr_multiplier(progress)
    muon_momentum = get_muon_momentum(step)
    muon_weight_decay = get_weight_decay(progress)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group["kind"] == "muon":
            group["momentum"] = muon_momentum
            group["weight_decay"] = muon_weight_decay
    optimizer.step()
    compiled_model.zero_grad(set_to_none=True)

    train_loss_f = train_loss.item()
    if math.isnan(train_loss_f) or train_loss_f > 100:
        raise RuntimeError(f"Training diverged (loss={train_loss_f})")
    return train_loss_f, x, y, epoch, lrm


def build_model_config(depth, vocab_size, sharing_plan=None):
    base_dim = depth * ASPECT_RATIO
    model_dim = ((base_dim + HEAD_DIM - 1) // HEAD_DIM) * HEAD_DIM
    num_heads = model_dim // HEAD_DIM
    return GPTConfig(
        sequence_len=MAX_SEQ_LEN,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
        window_pattern=WINDOW_PATTERN,
        sharing_plan=sharing_plan_to_json(sharing_plan),
    )


def build_model(config):
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=DEVICE)
    model.init_weights()
    return model


def get_experiment_output_dir(root_dir, index, spec):
    return root_dir / f"{index:02d}_{sanitize_name(spec.name)}"


@torch.no_grad()
def evaluate_validation_loss(model, tokenizer, batch_size, eval_tokens=VAL_LOSS_EVAL_TOKENS):
    was_training = model.training
    model.eval()
    val_loader = make_dataloader(tokenizer, batch_size, MAX_SEQ_LEN, "val")
    tokens_per_batch = batch_size * MAX_SEQ_LEN
    num_batches = max(1, math.ceil(eval_tokens / tokens_per_batch))
    total_loss = 0.0
    total_tokens = 0
    with torch.amp.autocast(device_type="cuda", dtype=AUTOCAST_DTYPE):
        for _ in range(num_batches):
            x, y, _ = next(val_loader)
            loss = model(x, y, reduction="sum")
            total_loss += float(loss.item())
            total_tokens += int((y != -1).sum().item())
    if was_training:
        model.train()
    return total_loss / max(total_tokens, 1)


def plan_followup_experiments(baseline_result, num_experiments):
    followup_count = max(0, num_experiments - 1)
    if followup_count == 0:
        return []
    activation_similarity = baseline_result["activation_similarity"]
    weight_similarity = baseline_result["weight_similarity"]
    if activation_similarity is None or weight_similarity is None:
        raise RuntimeError("Baseline similarity analysis is required to plan follow-up experiments.")

    followups = []
    within_activation = activation_similarity["within_attention"]
    within_weight = weight_similarity["within_attention"]
    within_candidates = [
        ("attn_k_from_q", 0, "attn_k", "attn_q", "Tie K to Q inside the most similar attention layer."),
        ("attn_v_from_q", 1, "attn_v", "attn_q", "Tie V to Q inside the most similar attention layer."),
        ("attn_v_from_k", 2, "attn_v", "attn_k", "Tie V to K inside the most similar attention layer."),
    ]
    for slug, pair_idx, dst_family, src_family, description in within_candidates:
        combined_scores = 0.75 * within_activation[:, pair_idx] + 0.25 * np.vectorize(normalize_cosine_similarity)(within_weight[:, pair_idx])
        layer_idx = int(np.argmax(combined_scores))
        rationale = {
            "source": "baseline_similarity",
            "pair_name": ATTN_PAIR_NAMES[pair_idx],
            "layer_idx": layer_idx,
            "activation_cka": float(within_activation[layer_idx, pair_idx]),
            "weight_cosine": float(within_weight[layer_idx, pair_idx]),
            "combined_score": float(combined_scores[layer_idx]),
        }
        followups.append(ExperimentSpec(
            name=f"{slug}_l{layer_idx}",
            description=description,
            sharing_plan={f"{dst_family}_{layer_idx}": f"{src_family}_{layer_idx}"},
            collect_similarity=False,
            rationale=rationale,
        ))

    family_descriptions = [
        ("mlp_cfc", "Tie the second MLP expansion matrix to the most similar earlier one."),
        ("mlp_cproj", "Tie the second MLP projection matrix to the most similar earlier one."),
    ]
    for family, description in family_descriptions:
        activation_matrix = activation_similarity["families"][family]
        weight_matrix = weight_similarity["families"][family]
        best_score = -1.0
        best_pair = None
        for src_idx in range(len(activation_matrix)):
            for dst_idx in range(src_idx + 1, len(activation_matrix)):
                combined = 0.75 * activation_matrix[src_idx, dst_idx] + 0.25 * normalize_cosine_similarity(weight_matrix[src_idx, dst_idx])
                if combined > best_score:
                    best_score = float(combined)
                    best_pair = (src_idx, dst_idx)
        src_idx, dst_idx = best_pair
        rationale = {
            "source": "baseline_similarity",
            "family": family,
            "src_layer": src_idx,
            "dst_layer": dst_idx,
            "activation_cka": float(activation_matrix[src_idx, dst_idx]),
            "weight_cosine": float(weight_matrix[src_idx, dst_idx]),
            "combined_score": best_score,
        }
        followups.append(ExperimentSpec(
            name=f"{family}_share_l{src_idx}_to_l{dst_idx}",
            description=description,
            sharing_plan={f"{family}_{dst_idx}": f"{family}_{src_idx}"},
            collect_similarity=False,
            rationale=rationale,
        ))

    return followups[:followup_count]


def save_suite_summary(suite_dir, payload):
    json_dump(suite_dir / "suite_results.json", payload)


def serializable_result(result):
    payload = {k: v for k, v in result.items() if k not in {"history", "activation_similarity", "weight_similarity"}}
    payload["history_length"] = len(result.get("history", {}).get("step", []))
    return payload


def build_suite_payload(results, suite_config):
    return {
        "suite_config": suite_config,
        "experiments": [serializable_result(result) for result in results],
    }


def plot_suite_loss_curves(suite_dir, results):
    completed = [result for result in results if result.get("history", {}).get("step")]
    if not completed:
        return
    style = get_plot_style()
    background = style["background"]
    panel = style["panel"]
    text = style["text"]

    def render(x_key, x_label, filename):
        fig, ax = plt.subplots(figsize=(11.5, 6.5), constrained_layout=True)
        fig.patch.set_facecolor(background)
        style_axes(ax, style)
        for idx, result in enumerate(completed):
            history = result["history"]
            color = style["line_colors"][idx % len(style["line_colors"])]
            ax.plot(
                history[x_key],
                history["smooth_loss"],
                linewidth=2.4,
                color=color,
                label=f"{result['name']} ({result['val_loss']:.4f})",
            )
        ax.set_title(f"Training loss comparison by {x_label.lower()}", fontsize=15, pad=14, weight="bold")
        ax.set_xlabel(x_label)
        ax.set_ylabel("EMA training loss")
        legend = ax.legend(frameon=True, facecolor=panel, edgecolor="#c6b8a6", fontsize=9)
        for label in legend.get_texts():
            label.set_color(text)
        fig.savefig(suite_dir / filename, dpi=220)
        plt.close(fig)

    render("step", "Step", "suite_loss_vs_step.png")
    render("training_seconds", "Training seconds", "suite_loss_vs_time.png")


def write_suite_report(suite_dir, results, suite_config):
    baseline = results[0]
    lines = [
        "# Similarity-Guided Weight Sharing Report",
        "",
        f"- Training budget per run: {suite_config['training_budget_seconds']:.1f}s",
        f"- Max wall-clock per run: {suite_config['max_wallclock_seconds']:.1f}s",
        f"- Untimed warmup steps per run: {suite_config['warmup_steps']}",
        f"- Planned experiments: {suite_config['num_experiments']}",
        f"- Original `prepare.py` budget kept unchanged at {TIME_BUDGET}s; this campaign uses a local override in `train.py`.",
        "- Timed comparisons use `time.perf_counter()` after an untimed warmup and state reset.",
        "",
        "## Baseline Findings",
    ]
    if baseline.get("activation_similarity") is not None:
        within = baseline["activation_similarity"]["within_attention"]
        weight_within = baseline["weight_similarity"]["within_attention"]
        best_pair_score = None
        best_pair_meta = None
        for pair_idx, pair_name in enumerate(ATTN_PAIR_NAMES):
            layer_idx = int(np.argmax(within[:, pair_idx]))
            score = float(within[layer_idx, pair_idx])
            if best_pair_score is None or score > best_pair_score:
                best_pair_score = score
                best_pair_meta = (pair_name, layer_idx, score, float(weight_within[layer_idx, pair_idx]))
        pair_name, layer_idx, act_score, weight_score = best_pair_meta
        lines.extend([
            f"- Highest within-layer attention activation similarity: {pair_name} at layer {layer_idx} with CKA {act_score:.4f} and weight cosine {weight_score:.4f}.",
        ])
        for family in ("mlp_cfc", "mlp_cproj"):
            matrix = baseline["activation_similarity"]["families"][family]
            best_score = -1.0
            best_pair = None
            for i in range(matrix.shape[0]):
                for j in range(i + 1, matrix.shape[1]):
                    if matrix[i, j] > best_score:
                        best_score = float(matrix[i, j])
                        best_pair = (i, j)
            lines.append(f"- Strongest {family} cross-layer activation similarity: layers {best_pair[0]} and {best_pair[1]} with CKA {best_score:.4f}.")
    lines.extend([
        "",
        "## Experiment Table",
        "",
        "| Experiment | Sharing | Val Loss | Steps | Tokens (M) | Training s | Timed wall s | Warmup s | Stop reason |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for result in results:
        lines.append(
            f"| {result['name']} | {sharing_summary(result['sharing_plan'])} | {result['val_loss']:.6f} | "
            f"{result['num_steps']} | {result['total_tokens_M']:.2f} | {result['training_seconds']:.1f} | "
            f"{result['timed_wallclock_seconds']:.1f} | {result['warmup_seconds']:.1f} | {result['stop_reason']} |"
        )
    ranked = sorted(results, key=lambda item: item["val_loss"])
    best = ranked[0]
    delta = best["val_loss"] - baseline["val_loss"]
    lines.extend([
        "",
        "## Summary",
        "",
        f"- Best run: `{best['name']}` with val_loss {best['val_loss']:.6f}.",
        f"- Delta vs baseline: {delta:+.6f} val_loss.",
        "- Training curves are saved as `suite_loss_vs_step.png` and `suite_loss_vs_time.png` using timed seconds only.",
        "- Baseline similarity diagnostics are saved in the baseline run directory.",
    ])
    (suite_dir / "suite_report.md").write_text("\n".join(lines))


def run_training_experiment(spec, tokenizer, vocab_size, run_dir, training_budget_seconds, max_wallclock_seconds, warmup_steps):
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(42)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    gc.collect()

    overall_start = time.perf_counter()
    config = build_model_config(DEPTH, vocab_size, sharing_plan=spec.sharing_plan)
    model = build_model(config)
    analysis_model = model
    initial_state_dict = clone_state_dict_to_cpu(model)
    param_counts = model.num_scaling_params()
    num_params = param_counts["total"]
    num_flops_per_token = model.estimate_flops()
    tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
    assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0
    grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd

    print(f"Experiment: {spec.name}")
    print(f"Description: {spec.description}")
    print(f"Sharing plan: {sharing_summary(spec.sharing_plan)}")
    print(f"Model config: {asdict(config)}")
    print("Parameter counts:")
    for key, value in param_counts.items():
        print(f"  {key:24s}: {value:,}")
    print(f"Estimated FLOPs per token: {num_flops_per_token:e}")
    print(f"Gradient accumulation steps: {grad_accum_steps}")
    print(f"Untimed warmup steps: {warmup_steps}")

    optimizer = setup_experiment_optimizer(model)

    compiled_model = torch.compile(model, dynamic=False)
    warmup_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")
    x, y, _ = next(warmup_loader)
    setup_seconds = time.perf_counter() - overall_start
    warmup_start = time.perf_counter()
    for warmup_step in range(warmup_steps):
        torch.cuda.synchronize()
        train_loss_f, x, y, _, _ = execute_training_step(
            compiled_model,
            optimizer,
            warmup_loader,
            x,
            y,
            grad_accum_steps,
            progress=0.0,
            step=warmup_step,
        )
        torch.cuda.synchronize()
        print(
            f"\rwarmup {warmup_step + 1:02d}/{warmup_steps:02d} | loss: {train_loss_f:.6f}    ",
            end="",
            flush=True,
        )
    if warmup_steps:
        print()
    warmup_seconds = time.perf_counter() - warmup_start

    model.load_state_dict(initial_state_dict)
    del initial_state_dict
    optimizer = setup_experiment_optimizer(model)
    seed_everything(42)
    train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")
    x, y, epoch = next(train_loader)
    torch.cuda.reset_peak_memory_stats()
    timed_start = time.perf_counter()

    step = 0
    smooth_train_loss = 0.0
    total_training_time = 0.0
    steady_state_training_time = 0.0
    history = {
        "step": [],
        "training_seconds": [],
        "wallclock_seconds": [],
        "loss": [],
        "smooth_loss": [],
    }
    stop_reason = "max_steps"

    while True:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        progress = min(total_training_time / max(training_budget_seconds, 1e-6), 1.0)
        train_loss_f, x, y, epoch, lrm = execute_training_step(
            compiled_model,
            optimizer,
            train_loader,
            x,
            y,
            grad_accum_steps,
            progress,
            step,
        )
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        dt = t1 - t0
        total_training_time += dt
        if step > 10:
            steady_state_training_time += dt

        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1))
        tok_per_sec = int(TOTAL_BATCH_SIZE / dt)
        mfu = 100 * num_flops_per_token * TOTAL_BATCH_SIZE / dt / H100_BF16_PEAK_FLOPS
        history["step"].append(step)
        history["training_seconds"].append(total_training_time)
        history["wallclock_seconds"].append(time.perf_counter() - timed_start)
        history["loss"].append(train_loss_f)
        history["smooth_loss"].append(float(debiased_smooth_loss))

        print(
            f"\rstep {step:05d} | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | "
            f"dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} | mfu: {mfu:.1f}% | epoch: {epoch}    ",
            end="",
            flush=True,
        )

        if step == 0:
            gc.collect()
            gc.freeze()
            gc.disable()
        elif (step + 1) % 5000 == 0:
            gc.collect()

        step += 1
        wallclock_elapsed = time.perf_counter() - timed_start
        if total_training_time >= training_budget_seconds:
            stop_reason = "training_budget"
            break
        if wallclock_elapsed >= max_wallclock_seconds:
            stop_reason = "wallclock_cap"
            break
        if step >= MAX_STEPS:
            stop_reason = "max_steps"
            break

    print()
    timed_wallclock_seconds = time.perf_counter() - timed_start
    total_tokens = step * TOTAL_BATCH_SIZE
    plot_single_training_curve(run_dir, history, spec.name)
    history_path = run_dir / "training_history.npz"
    np.savez_compressed(
        history_path,
        step=np.asarray(history["step"], dtype=np.int32),
        training_seconds=np.asarray(history["training_seconds"], dtype=np.float32),
        wallclock_seconds=np.asarray(history["wallclock_seconds"], dtype=np.float32),
        loss=np.asarray(history["loss"], dtype=np.float32),
        smooth_loss=np.asarray(history["smooth_loss"], dtype=np.float32),
    )
    val_loss, activation_similarity, weight_similarity = run_final_analysis(
        analysis_model,
        tokenizer,
        run_dir,
        DEVICE_BATCH_SIZE,
        collect_similarity=spec.collect_similarity,
    )
    checkpoint_payload = {
        "model_state_dict": analysis_model.state_dict(),
        "config": asdict(config),
        "step": step,
        "val_loss": val_loss,
        "experiment_name": spec.name,
        "sharing_plan": sharing_plan_to_json(spec.sharing_plan),
    }
    torch.save(checkpoint_payload, run_dir / "model_final.pt")

    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    steady_state_mfu = 0.0
    if steady_state_training_time > 0 and step > 10:
        steady_state_mfu = 100 * num_flops_per_token * TOTAL_BATCH_SIZE * (step - 10) / steady_state_training_time / H100_BF16_PEAK_FLOPS
    total_seconds = time.perf_counter() - overall_start
    result = {
        "name": spec.name,
        "description": spec.description,
        "sharing_plan": sharing_plan_to_json(spec.sharing_plan),
        "rationale": spec.rationale,
        "run_dir": str(run_dir),
        "val_loss": float(val_loss),
        "training_seconds": float(total_training_time),
        "timed_wallclock_seconds": float(timed_wallclock_seconds),
        "setup_seconds": float(setup_seconds),
        "warmup_seconds": float(warmup_seconds),
        "warmup_steps": int(warmup_steps),
        "total_seconds": float(total_seconds),
        "peak_vram_mb": float(peak_vram_mb),
        "mfu_percent": float(steady_state_mfu),
        "total_tokens_M": float(total_tokens / 1e6),
        "num_steps": int(step),
        "num_params_M": float(num_params / 1e6),
        "depth": int(config.n_layer),
        "stop_reason": stop_reason,
        "best_smooth_loss": float(min(history["smooth_loss"]) if history["smooth_loss"] else float("inf")),
        "best_step": int(history["step"][int(np.argmin(history["smooth_loss"]))] if history["smooth_loss"] else -1),
        "artifacts_dir": str(run_dir),
        "history_path": str(history_path),
        "history": history,
        "activation_similarity": activation_similarity,
        "weight_similarity": weight_similarity,
    }
    json_dump(run_dir / "summary.json", serializable_result(result))

    del compiled_model, model, analysis_model, optimizer, train_loader, checkpoint_payload
    torch.cuda.empty_cache()
    gc.collect()
    return result


def run_suite(tokenizer, vocab_size, args):
    suite_dir = args.suite_output_dir or Path("artifacts") / f"similarity_suite_{time.strftime('%Y%m%d_%H%M%S')}"
    suite_dir.mkdir(parents=True, exist_ok=True)
    suite_config = {
        "training_budget_seconds": args.training_budget_seconds,
        "max_wallclock_seconds": args.max_wallclock_seconds,
        "num_experiments": args.num_experiments,
        "warmup_steps": args.warmup_steps,
        "device_batch_size": DEVICE_BATCH_SIZE,
        "total_batch_size": TOTAL_BATCH_SIZE,
        "depth": DEPTH,
    }
    baseline_spec = ExperimentSpec(
        name="baseline",
        description="3-minute baseline used to plan similarity-guided parameter sharing experiments.",
        sharing_plan=None,
        collect_similarity=True,
        rationale={"source": "manual_baseline"},
    )
    results = []
    baseline_result = run_training_experiment(
        baseline_spec,
        tokenizer,
        vocab_size,
        get_experiment_output_dir(suite_dir, 1, baseline_spec),
        args.training_budget_seconds,
        args.max_wallclock_seconds,
        args.warmup_steps,
    )
    results.append(baseline_result)
    save_suite_summary(suite_dir, build_suite_payload(results, suite_config))

    followups = plan_followup_experiments(baseline_result, args.num_experiments)
    json_dump(
        suite_dir / "planned_experiments.json",
        [
            {
                "name": spec.name,
                "description": spec.description,
                "sharing_plan": sharing_plan_to_json(spec.sharing_plan),
                "rationale": spec.rationale,
            }
            for spec in followups
        ],
    )
    for index, spec in enumerate(followups, start=2):
        result = run_training_experiment(
            spec,
            tokenizer,
            vocab_size,
            get_experiment_output_dir(suite_dir, index, spec),
            args.training_budget_seconds,
            args.max_wallclock_seconds,
            args.warmup_steps,
        )
        results.append(result)
        save_suite_summary(suite_dir, build_suite_payload(results, suite_config))

    plot_suite_loss_curves(suite_dir, results)
    write_suite_report(suite_dir, results, suite_config)
    save_suite_summary(suite_dir, build_suite_payload(results, suite_config))
    return results, suite_dir


def analyze_checkpoint(tokenizer, args):
    checkpoint_payload = torch.load(args.analyze_checkpoint, map_location="cpu")
    config = GPTConfig(**checkpoint_payload["config"])
    model = build_model(config)
    model.load_state_dict(checkpoint_payload["model_state_dict"])
    output_dir = args.analysis_output_dir or args.analyze_checkpoint.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    val_loss, activation_similarity, weight_similarity = run_final_analysis(
        model,
        tokenizer,
        output_dir,
        DEVICE_BATCH_SIZE,
        collect_similarity=True,
    )
    print("---")
    print(f"val_loss:         {val_loss:.6f}")
    print(f"artifacts_dir:    {output_dir}")
    if activation_similarity is not None:
        for layer_idx, layer_values in enumerate(activation_similarity["within_attention"]):
            print(
                f"layer_{layer_idx}_cka_qk_qv_kv: "
                f"{layer_values[0]:+.4f}, {layer_values[1]:+.4f}, {layer_values[2]:+.4f}"
            )
    del model
    torch.cuda.empty_cache()


def run_single(tokenizer, vocab_size, args):
    output_dir = args.analysis_output_dir or Path("artifacts") / f"single_run_{time.strftime('%Y%m%d_%H%M%S')}"
    spec = ExperimentSpec(
        name="single_run",
        description="Single training run.",
        sharing_plan=None,
        collect_similarity=True,
        rationale={"source": "manual_single"},
    )
    result = run_training_experiment(
        spec,
        tokenizer,
        vocab_size,
        output_dir,
        args.training_budget_seconds,
        args.max_wallclock_seconds,
        args.warmup_steps,
    )
    print("---")
    print(f"val_loss:         {result['val_loss']:.6f}")
    print(f"training_seconds: {result['training_seconds']:.1f}")
    print(f"timed_wallclock:  {result['timed_wallclock_seconds']:.1f}")
    print(f"warmup_seconds:   {result['warmup_seconds']:.1f}")
    print(f"total_seconds:    {result['total_seconds']:.1f}")
    print(f"peak_vram_mb:     {result['peak_vram_mb']:.1f}")
    print(f"mfu_percent:      {result['mfu_percent']:.2f}")
    print(f"total_tokens_M:   {result['total_tokens_M']:.1f}")
    print(f"num_steps:        {result['num_steps']}")
    print(f"num_params_M:     {result['num_params_M']:.1f}")
    print(f"depth:            {result['depth']}")
    print(f"stop_reason:      {result['stop_reason']}")
    print(f"best_smooth_loss: {result['best_smooth_loss']:.6f}")
    print(f"best_step:        {result['best_step']}")
    print(f"artifacts_dir:    {result['artifacts_dir']}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train baseline/follow-up experiments or regenerate analysis plots.")
    parser.add_argument("--suite", action="store_true", help="Run the full similarity-guided experiment suite.")
    parser.add_argument("--num-experiments", type=int, default=DEFAULT_NUM_EXPERIMENTS, help="Total experiments to run in suite mode.")
    parser.add_argument("--training-budget-seconds", type=float, default=DEFAULT_TRAINING_BUDGET_SECONDS, help="Per-experiment training budget in seconds.")
    parser.add_argument("--max-wallclock-seconds", type=float, default=DEFAULT_MAX_WALLCLOCK_SECONDS, help="Per-experiment max wall-clock in seconds.")
    parser.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS, help="Untimed optimizer steps used to warm compilation/cache before resetting state.")
    parser.add_argument("--suite-output-dir", type=Path, default=None, help="Optional output directory for suite mode.")
    parser.add_argument("--analyze-checkpoint", type=Path, default=None, help="Skip training and regenerate similarity artifacts from a checkpoint.")
    parser.add_argument("--analysis-output-dir", type=Path, default=None, help="Optional output directory for single run or analysis mode.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_experiments < 1:
        raise ValueError("--num-experiments must be >= 1")
    torch.set_float32_matmul_precision("high")
    tokenizer = Tokenizer.from_directory()
    vocab_size = tokenizer.get_vocab_size()
    print(f"Vocab size: {vocab_size:,}")
    print(f"Campaign training budget: {args.training_budget_seconds:.1f}s (prepare.py default remains {TIME_BUDGET}s)")
    print(f"Campaign wall-clock cap: {args.max_wallclock_seconds:.1f}s")
    print(f"Untimed warmup steps: {args.warmup_steps}")
    print(f"CKA analysis: batches={CKA_ANALYSIS_BATCHES}, max_samples={CKA_MAX_SAMPLES}")
    if args.analyze_checkpoint is not None:
        analyze_checkpoint(tokenizer, args)
    elif args.suite:
        results, suite_dir = run_suite(tokenizer, vocab_size, args)
        print("---")
        print(f"suite_dir:         {suite_dir}")
        print(f"num_experiments:   {len(results)}")
        best = min(results, key=lambda item: item["val_loss"])
        print(f"best_experiment:   {best['name']}")
        print(f"best_val_loss:     {best['val_loss']:.6f}")
    else:
        run_single(tokenizer, vocab_size, args)


if __name__ == "__main__":
    main()
