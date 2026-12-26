# 04 · Running all four compute-matched arms

All four experimental arms (`frozen`, `ttt`, `frozen-more-demos`, `frozen-sc`)
sit behind one function: `run_instance()` in `ttt/arms.py`. Every arm answers
the same paired `Instance` and returns an `InstanceResult` carrying both a
`Prediction` and a phase-split `CostRecord`.

## Run all four arms on one paired instance

```python
from ttt.arms import run_instance
from ttt.config import AdaptConfig, Config, DataConfig, EvalConfig, ModelConfig
from ttt.cost import ModelProfile
from ttt.data.build import build_instances
from ttt.models import tiny_setup

model, tok = tiny_setup(seed=0)
for p in model.parameters():
    p.requires_grad_(False)
profile = ModelProfile.from_model(model)

base_cfg = Config(
    arm="frozen",
    data=DataConfig(task="synth3", shift="symbol", n_demos=6, n_instances=1, demo_pool=120),
    model=ModelConfig(base_model="tiny", device="cpu", dtype="float32"),
    adapt=AdaptConfig(objective="loo", steps=4, lr=5e-3, lora_rank=4, max_delta_ratio=1e3),
    eval=EvalConfig(more_demos=12, sc_samples=4, max_new_tokens=4),
)
inst0 = build_instances(base_cfg)[0]

for arm in ("frozen", "ttt", "frozen-more-demos", "frozen-sc"):
    c = Config(
        arm=arm,
        data=base_cfg.data,
        model=base_cfg.model,
        adapt=base_cfg.adapt,
        eval=EvalConfig(
            more_demos=12,
            sc_samples=4 if arm == "frozen-sc" else 1,
            max_new_tokens=4,
        ),
    )
    r = run_instance(model, tok, inst0, c, profile=profile)
    print(
        f"{arm:18s}  pred={r.prediction.predicted_label}  gold={r.prediction.gold_label}  "
        f"adapt_flops={r.cost.adapt_flops:10.0f}  ans_flops={r.cost.answer_flops:9.0f}  "
        f"overhead={r.cost.overhead_ratio:5.2f}x"
    )
```

Output:

```text
frozen              pred=c0  gold=c1  adapt_flops=         0  ans_flops= 41408064  overhead= 1.00x
ttt                 pred=c0  gold=c1  adapt_flops= 344659968  ans_flops= 41408064  overhead= 9.32x
frozen-more-demos   pred=c0  gold=c1  adapt_flops=         0  ans_flops=112072256  overhead= 1.00x
frozen-sc           pred=c0  gold=c1  adapt_flops=         0  ans_flops= 88784384  overhead= 1.00x
```

## Reading the cost breakdown

- **`frozen`:** 41.4M FLOPs for a single KV-cached ranking pass.
- **`ttt`:** Identical 41.4M answer FLOPs plus 344.7M adaptation FLOPs (4 steps
  of `loo` over 6 demos, with LoRA backward billed at 2× forward), giving a
  **9.32×** total overhead relative to the answer pass.
- **`frozen-more-demos`:** Uses 12 demos (`inst0.demos + inst0.extra_demos`, so
  the original 6 demos are an exact prefix). Answer FLOPs rise to 112.1M —
  super-linear in prompt length because `forward_flops()` includes the
  quadratic attention term \(4 L s^2 h\).
- **`frozen-sc`:** Samples 4 completions and majority-votes the parsed labels
  (88.8M FLOPs).

## Running via the CLI

The same four arms run over a full dataset and write resumable JSONL logs via
`python -m ttt.run`:

```bash
python -m ttt.run --task synth3 --shift symbol --base-model tiny \
  --n-instances 12 --n-demos 6 --arm ttt --objective loo --steps 4 --lr 5e-3
```
