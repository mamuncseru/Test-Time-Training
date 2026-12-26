# 01 · Distribution shifts and prompts

Every downstream component in `ttt` consumes an `Instance`: \(k\)
demonstrations plus one query, paired with a `LabelScheme` and a
`PromptTemplate`. Keeping **canonical labels** (`c0`, `c1`, `c2`) separate from
**surface words** (`alpha`, `foo`, `beta`) is what makes controlled distribution
shifts exact.

## Compare all four shifts on the same instance

Run this snippet from the repository root:

```python
from ttt.data.build import build_synthetic_instances
from ttt.data.render import instance_prompt, instance_choices, instance_gold

for shift in ("none", "symbol", "permute", "format"):
    inst = build_synthetic_instances(
        n_instances=1, n_demos=3, n_labels=3, shift=shift, seed=0
    )[0]
    print(f"--- shift={shift} ---")
    print("words:  ", inst.scheme.words)
    print("choices:", list(instance_choices(inst)), "gold:", repr(instance_gold(inst)))
    if shift in ("symbol", "format"):
        print(instance_prompt(inst))
```

Output:

```text
--- shift=none ---
words:   {'c0': 'alpha', 'c1': 'beta', 'c2': 'gamma'}
choices: [' alpha', ' beta', ' gamma'] gold: ' beta'
--- shift=symbol ---
words:   {'c0': 'foo', 'c1': 'bar', 'c2': 'baz'}
choices: [' foo', ' bar', ' baz'] gold: ' bar'
Classify each item.

Item: some ratchet each gudgeon
Class: baz

Item: that tundra the corvid
Class: bar

Item: every vane some vane
Class: foo

Item: another mistral every plinth
Class:
--- shift=permute ---
words:   {'c0': 'beta', 'c1': 'gamma', 'c2': 'alpha'}
choices: [' beta', ' gamma', ' alpha'] gold: ' gamma'
--- shift=format ---
words:   {'c0': 'alpha', 'c1': 'beta', 'c2': 'gamma'}
choices: [' alpha', ' beta', ' gamma'] gold: ' beta'
[[ INPUT ]] some ratchet each gudgeon
[[ OUTPUT ]] gamma
<|sep|>
[[ INPUT ]] that tundra the corvid
[[ OUTPUT ]] beta
<|sep|>
[[ INPUT ]] every vane some vane
[[ OUTPUT ]] alpha
<|sep|>
[[ INPUT ]] another mistral every plinth
[[ OUTPUT ]]
```

## What to notice

1. **The same demos and query appear in every shift.** Because sampling is
   keyed by `(seed, index)`, only the `LabelScheme` (`symbol`, `permute`) or
   `PromptTemplate` (`format`) changes.
2. **`permute` is a derangement.** Every canonical label rotates by one step
   (`alpha -> beta -> gamma -> alpha`), so no label accidentally keeps its
   natural word.
3. **No trailing space after `Class:` or `[[ OUTPUT ]]`.** The leading space is
   carried by `continuation()`, so `prompt + choice` matches the exact string
   format of a demonstration. That keeps BPE token boundaries consistent
   between training (`loo`) and evaluation (`predict_by_ranking`).

## CLI shortcut

For any cached or synthetic task, inspect instance 0 without writing code:

```bash
python -m ttt.run --task synth3 --shift symbol --n-demos 4 --show-prompt
```
