# microgpt4j

A Java 21 port of [Andrej Karpathy's `microgpt.py`](http://karpathy.github.io/2026/02/12/microgpt/) — *the most atomic way to train and run inference for a GPT*.

> *This file is the complete algorithm. Everything else is just efficiency.* — @karpathy

A single file, zero dependencies, ~270 lines. Trains a 4192-parameter character-level transformer on ~32k names and samples new ones.

## Run

Requires JDK 21+.

```bash
java Microgpt.java
```

On first run it downloads `input.txt` (the names dataset), trains for 1000 steps, saves weights to `model.txt`, then prints 20 hallucinated names. On subsequent runs it loads `model.txt` and skips straight to inference.

To retrain from scratch: `rm model.txt` and run again.

## Expected output

```
num docs: 32033
vocab size: 27
num params: 4192
step 1000 / 1000 | loss 2.4970
saved weights to model.txt

--- inference (new, hallucinated names) ---
sample  1: shade
sample  2: saeyle
sample  3: jara
sample  4: aryan
sample  5: dlana
sample  6: amela
sample  7: kazd
sample  8: jana
sample  9: keria
sample 10: jahan
...
```

Training takes ~7 seconds on a modern CPU.

## What's inside

The same six conceptual pieces as the Python original:

1. **Dataset** — list of names, one per line
2. **Tokenizer** — character → int id, plus a special BOS token
3. **Autograd** — a scalar `Value` class that tracks a computation graph and backpropagates via the chain rule
4. **Parameters** — `wte`, `wpe`, `lm_head`, plus per-layer attention and MLP matrices, all flat-listed for the optimizer
5. **Architecture** — a 1-layer GPT-2-style transformer (RMSNorm, no biases, ReLU MLP) with KV cache
6. **Training loop** — Adam with linear LR decay, cross-entropy on next-token prediction

## Notable porting choices

- `backward()` uses an **iterative** post-order DFS — the computation graph reaches ~150k nodes per step, which would blow the default JVM stack with the natural recursive version.
- `Value` is mutable (data + grad). Identity-based `HashSet` for the visited set since `Object.equals/hashCode` are not overridden — same semantics as Python's default `set()` on user objects.
- No operator overloading in Java, so Python's `a + b` becomes `a.add(b)`, `a * b` becomes `a.mul(b)`, etc.
- `random.choices` → manual CDF sampling.
- `random.gauss(0, std)` → `Random.nextGaussian() * std`.

The model and Python original differ only in PRNG output; the algorithm is identical.

## Credits

All credit for the design and pedagogy goes to [Andrej Karpathy](https://karpathy.ai/). This is just a translation.
