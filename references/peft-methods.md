# PEFT Methods Reference

This reference preserves the PEFT algorithm knowledge of the original
`KalarisLabs/research-agent-skills` `peft-fine-tuning` skill (MIT; see
`THIRD_PARTY_NOTICES.md`), adapted to the YAML configuration used by this
skill. For cluster scheduling and distributed execution, see the other
references.

## Choosing a method

| Method | Trainable params | Memory | Speed | Best for |
|--------|------------------|--------|-------|----------|
| LoRA | ~0.1-1% | Low | Fast | General instruction tuning, domain adaptation |
| QLoRA | ~0.1-1% | Very low | Medium | Fitting 7B-70B models on limited GPU memory |
| AdaLoRA | ~0.1-1% | Low | Medium | Automatic per-layer rank allocation |
| IA3 | ~0.01% | Minimal | Fastest | Few-shot or lightweight adaptation |
| Prefix tuning | ~0.1% | Low | Medium | Generation control |
| Prompt tuning | ~0.001% | Minimal | Fast | Simple task adaptation, very low memory |

Use full fine-tuning instead when training a small model (<1B), when quality
requirements demand updating all weights, or when the domain shift is large.

The skill config selects the method with `peft.method`:
`lora`, `qlora`, `ia3`, `adalora`, `prefix_tuning`, or `prompt_tuning`.

## LoRA and QLoRA

Minimal LoRA configuration:

```yaml
model:
  name_or_path: /shared/models/Llama-3.1-8B-Instruct
  parameters_b: 8.0
  torch_dtype: bfloat16

peft:
  method: lora
  r: 16
  lora_alpha: 32            # rule of thumb: 2 * r
  lora_dropout: 0.05
  target_modules: all-linear
  bias: none
```

QLoRA adds a 4-bit quantization section:

```yaml
peft:
  method: qlora
  r: 16
  lora_alpha: 32
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]

quantization:
  load_in_4bit: true
  bnb_4bit_quant_type: nf4
  bnb_4bit_compute_dtype: bfloat16
  bnb_4bit_use_double_quant: true
```

The training script calls `prepare_model_for_kbit_training` before applying
adapters and keeps the base weights frozen. Use `optim: paged_adamw_8bit` for
large models on tight GPU memory.

### Rank and alpha

| Rank | Typical use |
|------|-------------|
| 4-8 | Prototyping, simple tasks, strict memory limits |
| 8-16 | Recommended starting point |
| 16-32 | General instruction tuning, domain adaptation |
| 32-64 | Complex tasks, code, large model domain adaptation |

`lora_alpha` controls the scaling of adapter updates; `alpha = 2 * r` is a good
default. For `r > 32`, consider `use_rslora: true`.

### Target modules

- Llama / Mistral / Qwen: `q_proj`, `k_proj`, `v_proj`, `o_proj`,
  `gate_proj`, `up_proj`, `down_proj`.
- GPT-2 / GPT-Neo: `c_attn`, `c_proj`, `c_fc`.
- Falcon / BLOOM: `query_key_value`, `dense`, `dense_h_to_4h`, `dense_4h_to_h`.
- PEFT 0.6+: `target_modules: all-linear` selects all linear modules; this is
  a convenient default but increases adapter size.

### Advanced LoRA options

```yaml
peft:
  method: lora
  r: 16
  lora_alpha: 32
  use_dora: true            # weight-decomposed LoRA
  modules_to_save: [lm_head]
```

- **DoRA** (`use_dora`) decomposes weights into magnitude and direction. It can
  improve instruction following at ~10% extra memory.
- **rsLoRA** (`use_rslora`) stabilizes scaling at higher rank.
- **LoftQ / PiSSA / EVA** initialization is selected with
  `peft.init_lora_weights` (for example `loftq`, `pissa`, `eva`) if supported by
  the installed PEFT version.
- **Layer targeting** can be configured with `layers_to_transform` and
  `layers_pattern`.

### AdaLoRA

```yaml
peft:
  method: adalora
  init_r: 64
  target_r: 16
  tinit: 200
  tfinal: 1000
  deltaT: 10
  beta1: 0.85
  beta2: 0.85
  orth_reg_weight: 0.5
  target_modules: all-linear
```

AdaLoRA starts with a larger rank and allocates rank per layer based on
importance. `target_r` must not exceed `init_r`.

### IA3

```yaml
peft:
  method: ia3
  target_modules: [q_proj, v_proj, k_proj, down_proj]
  feedforward_modules: [down_proj]
```

IA3 learns rescaling vectors and trains far fewer parameters than LoRA.

### Prefix and prompt tuning

```yaml
peft:
  method: prefix_tuning
  num_virtual_tokens: 20
  prefix_projection: true
```

```yaml
peft:
  method: prompt_tuning
  num_virtual_tokens: 20
  prompt_tuning_init: RANDOM
```

Prompt tuning is simplest and cheapest; prefix tuning learns virtual key/value
prefixes per layer.

## Loading, switching, and merging adapters

Load a trained adapter with the base model:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
model = PeftModel.from_pretrained(base, "./adapter")
tokenizer = AutoTokenizer.from_pretrained("./adapter")
```

Merge an adapter for deployment (no adapter overhead):

```python
merged = model.merge_and_unload()
merged.save_pretrained("./merged-model")
tokenizer.save_pretrained("./merged-model")
```

The skill provides `scripts/export_adapter.py`:

```bash
python scripts/export_adapter.py --source adapter --destination export/adapter
python scripts/export_adapter.py --source adapter --destination export/adapter \
  --config config.yaml --merge
```

Merging a QLoRA adapter requires dequantizing/reloading in higher precision and
can need much more memory than training; the export script warns about this.

Multiple adapters can share one base model:

```python
model.load_adapter("./adapter-sql", adapter_name="sql")
model.load_adapter("./adapter-summary", adapter_name="summary")
model.set_adapter("sql")
```

Use `with model.disable_adapter():` to compare against the base model.

## Training integration

The skill's `scripts/train.py` uses TRL `SFTTrainer` and `SFTConfig`. It
handles both current TRL (`max_length`, `eval_strategy`, `processing_class`)
and older signatures where those names differ.

For Axolotl/vLLM integration, keep PEFT knowledge separate from the cluster
layer:

- **Axolotl**: configure `adapter: qlora`, `lora_r`, `lora_alpha`,
  `lora_target_modules`; wrap the Axolotl launcher in the same sbatch
  resource/model environment rather than launching it on a login node.
- **vLLM**: load the base model with `enable_lora=True` and serve adapters via
  `LoRARequest`; use the exported adapter directory.

## Memory and quality troubleshooting

If GPU memory is exceeded:

1. Enable `training.gradient_checkpointing: true`.
2. Reduce `training.per_device_train_batch_size` to 1 and increase
   `gradient_accumulation_steps` to preserve the effective batch size.
3. Reduce `training.max_seq_length`.
4. Switch LoRA to QLoRA (`peft.method: qlora` with 4-bit quantization).
5. Lower `peft.r` or target fewer modules (attention-only instead of
   `all-linear`).
6. Use `optim: paged_adamw_8bit` or `adafactor`.
7. Remember that data-parallel PEFT replicates the full base model on every
   GPU; adding GPUs does **not** divide per-GPU weight memory.

If loss is flat or quality degrades:

- Verify the adapter is active and trainable parameter count is non-zero.
- Check learning rate (LoRA typically 1e-4 to 2e-4; QLoRA sometimes lower).
- Inspect decoded training samples to confirm formatting/tokenization.
- Increase rank/target modules and data quality before increasing epochs.
- Evaluate on a held-out validation set before merging/exporting.

## Citation notes

- LoRA: Hu et al., arXiv:2106.09685
- QLoRA: Dettmers et al., arXiv:2305.14314
- PEFT documentation: https://huggingface.co/docs/peft
