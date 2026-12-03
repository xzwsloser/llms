#!/usr/bin/env python3
"""
LLM Parameter & KV-Cache Calculator / Verifier.

Computes exact parameter breakdown (Embedding, Attention, Dense FFN, MoE,
Norms, LM Head, optional MTP) and per-token KV cache memory from Hugging Face
config.json or explicit CLI parameters.
"""
import argparse
import json
from pathlib import Path
from typing import Any, Dict


def swiglu_ffn_params(hidden_size: int, intermediate_size: int, bias: bool = False) -> int:
    # gate_proj, up_proj: hidden -> intermediate; down_proj: intermediate -> hidden
    base = 3 * hidden_size * intermediate_size
    if bias:
        base += 2 * intermediate_size + hidden_size
    return base


def calc_gqa_attention_params(cfg: Dict[str, Any]) -> int:
    h = cfg["hidden_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg.get("num_key_value_heads", n_heads)
    head_dim = cfg.get("head_dim", h // n_heads)
    bias = cfg.get("attention_bias", False)
    qk_norm = cfg.get("qk_norm", False)
    q = h * (n_heads * head_dim) + (n_heads * head_dim if bias else 0)
    k = h * (n_kv * head_dim) + (n_kv * head_dim if bias else 0)
    v = h * (n_kv * head_dim) + (n_kv * head_dim if bias else 0)
    o = (n_heads * head_dim) * h + (h if bias else 0)
    norm = 2 * head_dim if qk_norm else 0
    return q + k + v + o + norm


def calc_mla_attention_params(cfg: Dict[str, Any]) -> int:
    """DeepSeek-V2 / V3 Multi-Head Latent Attention (MLA) parameter count."""
    h = cfg["hidden_size"]
    n_heads = cfg["num_attention_heads"]
    q_lora = cfg.get("q_lora_rank")
    kv_lora = cfg["kv_lora_rank"]
    qk_nope = cfg["qk_nope_head_dim"]
    qk_rope = cfg["qk_rope_head_dim"]
    v_dim = cfg["v_head_dim"]

    if q_lora is None:
        q_params = h * n_heads * (qk_nope + qk_rope)
    else:
        q_a = h * q_lora
        q_a_norm = q_lora
        q_b = q_lora * n_heads * (qk_nope + qk_rope)
        q_params = q_a + q_a_norm + q_b

    kv_a = h * (kv_lora + qk_rope)
    kv_a_norm = kv_lora
    kv_b = kv_lora * n_heads * (qk_nope + v_dim)
    o_proj = n_heads * v_dim * h
    return q_params + kv_a + kv_a_norm + kv_b + o_proj


def analyze_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    h = cfg["hidden_size"]
    vocab = cfg["vocab_size"]
    n_layers = cfg["num_hidden_layers"]
    tie_emb = cfg.get("tie_word_embeddings", False)

    emb_params = vocab * h
    lm_head_params = 0 if tie_emb else vocab * h

    # Determine attention type
    is_mla = "kv_lora_rank" in cfg and cfg["kv_lora_rank"] is not None
    attn_per_layer = calc_mla_attention_params(cfg) if is_mla else calc_gqa_attention_params(cfg)

    # Determine MoE vs Dense layers
    first_k_dense = cfg.get("first_k_dense_replace", 0)
    n_routed = cfg.get("n_routed_experts") or cfg.get("num_local_experts") or cfg.get("num_experts") or 0
    n_shared = cfg.get("n_shared_experts") or 0
    top_k = cfg.get("num_experts_per_tok", 0)

    dense_inter = cfg.get("intermediate_size", 0)
    moe_inter = cfg.get("moe_intermediate_size", dense_inter)

    dense_ffn_per_layer = swiglu_ffn_params(h, dense_inter) if dense_inter else 0

    if n_routed > 0:
        has_bias = cfg.get("topk_method") == "noaux_tc"
        router_per_layer = h * n_routed + (n_routed if has_bias else 0)
        routed_expert_params = swiglu_ffn_params(h, moe_inter)
        shared_expert_params = swiglu_ffn_params(h, moe_inter * n_shared) if n_shared else 0
        moe_total_per_layer = router_per_layer + n_routed * routed_expert_params + shared_expert_params
        moe_active_per_layer = router_per_layer + top_k * routed_expert_params + shared_expert_params
    else:
        moe_total_per_layer = dense_ffn_per_layer
        moe_active_per_layer = dense_ffn_per_layer

    n_dense_layers = first_k_dense if n_routed > 0 else n_layers
    n_moe_layers = n_layers - n_dense_layers

    norm_per_layer = 2 * h  # input_layernorm + post_attention_layernorm
    final_norm = h

    total_attn = n_layers * attn_per_layer
    total_dense_ffn = n_dense_layers * dense_ffn_per_layer
    total_moe_ffn = n_moe_layers * moe_total_per_layer
    active_moe_ffn = n_moe_layers * moe_active_per_layer
    total_norms = n_layers * norm_per_layer + final_norm

    # MTP layers (e.g., DeepSeek-V3 num_nextn_predict_layers)
    n_mtp = cfg.get("num_nextn_predict_layers", 0)
    mtp_per_layer = 0
    if n_mtp > 0:
        # MTP block contains 2*h norms + eh_proj (2h*h) + 1 transformer block (same as MoE layer)
        mtp_per_layer = 2 * h + (2 * h * h) + attn_per_layer + moe_total_per_layer + norm_per_layer + h
    total_mtp = n_mtp * mtp_per_layer

    total_main = emb_params + lm_head_params + total_attn + total_dense_ffn + total_moe_ffn + total_norms
    total_with_mtp = total_main + total_mtp
    active_main = emb_params + lm_head_params + total_attn + total_dense_ffn + active_moe_ffn + total_norms

    # KV cache per token (in elements)
    if is_mla:
        kv_elems_per_layer = cfg["kv_lora_rank"] + cfg["qk_rope_head_dim"]
    else:
        n_heads = cfg["num_attention_heads"]
        n_kv = cfg.get("num_key_value_heads", n_heads)
        head_dim = cfg.get("head_dim", h // n_heads)
        kv_elems_per_layer = 2 * n_kv * head_dim

    kv_elems_total = n_layers * kv_elems_per_layer

    return {
        "model_type": cfg.get("model_type", "unknown"),
        "attention_type": "MLA" if is_mla else "GQA/MHA",
        "num_hidden_layers": n_layers,
        "dense_layers": n_dense_layers,
        "moe_layers": n_moe_layers,
        "mtp_layers": n_mtp,
        "embedding_params": emb_params,
        "lm_head_params": lm_head_params,
        "attn_per_layer": attn_per_layer,
        "total_attn_params": total_attn,
        "dense_ffn_per_layer": dense_ffn_per_layer,
        "total_dense_ffn_params": total_dense_ffn,
        "moe_total_per_layer": moe_total_per_layer,
        "moe_active_per_layer": moe_active_per_layer,
        "total_moe_ffn_params": total_moe_ffn,
        "active_moe_ffn_params": active_moe_ffn,
        "total_norms_params": total_norms,
        "total_mtp_params": total_mtp,
        "total_main_params": total_main,
        "total_with_mtp_params": total_with_mtp,
        "active_main_params": active_main,
        "kv_elems_per_layer_per_token": kv_elems_per_layer,
        "kv_elems_total_per_token": kv_elems_total,
        "kv_bytes_bf16_per_token": kv_elems_total * 2,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify LLM parameter and KV-cache counts from config.json")
    parser.add_argument("config_path", type=Path, help="Path to Hugging Face config.json")
    args = parser.parse_args()
    cfg = json.loads(args.config_path.read_text(encoding="utf-8"))
    res = analyze_config(cfg)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nSummary:")
    print(f"  Main Total Params : {res['total_main_params'] / 1e9:.3f} B")
    if res["mtp_layers"] > 0:
        print(f"  With MTP Params   : {res['total_with_mtp_params'] / 1e9:.3f} B")
    print(f"  Active Params     : {res['active_main_params'] / 1e9:.3f} B")
    print(f"  KV Cache (BF16)   : {res['kv_bytes_bf16_per_token'] / 1024:.2f} KiB / token")


if __name__ == "__main__":
    main()
