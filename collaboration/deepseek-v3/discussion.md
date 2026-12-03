# DeepSeek-V3 Gemini & GPT 协同讨论与事实核验记录

> **核验日期**：`2026-12-03`  
> **参与方**：Gemini（检索、参数脚本核算、图表与报告执笔）、GPT (`gpt-6.2-sol` via Codex CLI，源码/数学深度解析与技术审查)

## 1. 双方一致确认的核心结论

1. **参数量精确核算（`calc_params.py` vs GPT 核对）**：
   - 主体 61 层总参数量：`671,026,404,352`（**671.03 B**），其中前 3 层 Dense FFN 为 `1.189 B`，后 58 层 DeepSeekMoE 为 `656.570 B`（占主体 97.85%），61 层 MLA 为 `11.414 B`，Embedding + LM Head（`tie_word_embeddings=false`）共 `1.853 B`。
   - 含 1 层 MTP 模块总参数量：`682,636,472,320`（**682.64 B**，MTP 独立参数 `11.610 B`，不含物理共享的 Embedding 与 LM Head）。
   - 单 Token 激活参数量：`37,552,282,624`（**37.55 B**，占主体总参数 5.60%）。
2. **MLA 矩阵吸收的工程实现边界**：
   - 数学上 $W_h^{UK}$ 可吸收进 $q^C$，$W_h^{UV}$ 可与 $W_h^O$ 合并为 $\widetilde{W}_h^O = W_h^O W_h^{UV} \in \mathbb{R}^{7168 \times 512}$。
   - 但 GPT 核对 `official_model.py` (`MLA.forward` L494–496) 与 FLOPs 后指出：**官方实现并未将 $W^{UV}$ 预乘合并进 $W^O$**，而是先算 `scores @ kv_cache` 得到 `[B, L, H_p, 512]`，再分别执行 `W^{UV}`（251.66M FLOPs/tok/层）和 `wo`——因为预乘合并会将输入维从 $128 \times 128 = 16{,}384$ 膨胀到 $128 \times 512 = 65{,}536$（约 939.52M FLOPs/tok/层，增加 3.73× 计算量）。
   - **KV Cache 与 FLOPs 权衡**：`absorb` 路径将单 token 每层逻辑缓存从 `naive` 的 `40,960` 元素降至 `576` 元素（**压缩 71.11×，节省 98.59%**；相对 128 头对称 MHA `32,768` 元素节省 **98.24%**），但注意力配对计算量从 $81{,}920\,BLT$ 升至 $278{,}528\,BLT$（**3.4×**），属于典型**以计算换带宽/显存容量**。
3. **官方推理源码 vs Hugging Face 适配实现差异**：
   - `official_model.py` 实现 `naive` 与 `absorb` 双路径及 FP8 分块在线量化（`official_kernel.py`）；`Transformer.forward` L792 仅对末位 token 计算 logits，且 L788–789 的 `[L, L]` 掩码仅面向 `start_pos=0` prefill。
   - `hf_modeling_deepseek.py` 中的 `DeepseekV3Attention` 与 `DeepseekV3FlashAttention2` **均未实现矩阵吸收**，仍将 `compressed_kv` 展开为完整 `k_nope` 与 `value_states` 写入 `past_key_value`（FA2 路径甚至将 V pad 至 192 维，128K 上下文下逻辑 KV Cache 高达 732 GiB vs `absorb` 的 8.58 GiB）；同时 `MoEGate.forward` L438 对 `noaux_tc` 有 `assert not self.training`，仅用于推理。

## 2. 需在最终报告中重点澄清的细节

- **`bias` 与权重计算的解耦**：`Gate.forward` (L581–598) 中 `bias` 仅加在 `scores` 上用于选组和 Top-8 路由索引，**最终门控权重 `weights` 来自未加 bias 的 `original_scores`（sigmoid 亲和度）归一化后再乘 `routed_scaling_factor = 2.5`**。
- **FP8 `E5M6` 与 `ue8m0`**：论文 §3.3.3 中用于 Attention 后 Linear 输入的定制 `E5M6` 仅存在于闭源训练框架，开源 `official_kernel.py::act_quant_kernel` 固定输出 `float8_e4m3fn` 并可选 `ue8m0`（2 的整数幂 scale），且 `ColumnParallelLinear`/`RowParallelLinear` 未向 `linear()` 透传 `scale_fmt`。
- **数据配比披露边界**：arXiv:2412.19437 §4.1 仅定性说明提高了数学、代码比例并扩展了中英之外的多语言语料（总规模 14.8T tokens，FIM PSM 比例 0.1），**各语种/领域精确百分比未公开**，报告中须如实标注 **`未公开`**。
