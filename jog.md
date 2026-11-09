# jog.md — The Jog Stage (Revised)

## Purpose

The `tc-livive-org` lab teaches the AI lifecycle through tally marks (Crawl) and a conceptual training loop (Walk). The recurring critique is that no **actual model code** is present. The Jog stage answers this directly: a small, from-scratch **Rust MLP**, compiled to WASM, trained in the browser, with an **ONNX export path**.

It does not replace Crawl. It extends the ladder so every concept introduced by tally marks is re-encountered with real weights, real gradients, and real floating-point math — still rendered in the DOM, still inspectable.

## The Ladder

| Stage | Model | Math | Artifact |
|---|---|---|---|
| **Crawl** | Tally marks | Integer counts | In-memory table |
| **Walk** | Dials & training loop (conceptual) | Adjustable parameters | Conceptual |
| **Jog** | Rust MLP (WASM) | Weights, biases, gradients, loss | `.onnx` file |

## Task

The MLP trains on **the same 20 labeled review snippets** used in the Crawl stage. Binary sentiment, bag-of-words input, one hidden layer, sigmoid output, binary cross-entropy loss, gradient descent. Small enough to train on a Chromebook; small enough that every weight is a number a learner can read.

## The Four Pillars, Filled With Real Numbers

1. **Training Data** — the 20 snippets as rows of 0s and 1s.
2. **Trained Model** — `W1`, `b1`, `W2`, `b2` as Rust structs, rendered as DOM tables, updating live during training.
3. **Loaded Model** — the same weights deserialized from a checkpoint into WASM memory. Loading is file I/O; nothing learns.
4. **Inference** — a forward pass where every `x · W + b` is traceable, ending in a visible logit and sigmoid.

## Why the ONNX Export

The export is **not** a feed into a downstream application. It exists to prove three things:

- **Portability** — the trained weights leave the lab and load in a standard runtime (ONNX Runtime Web on a bare inference page, or `onnxruntime` in a notebook).
- **Inspectability** — the `.onnx` file opens in Netron; graph and initializers are readable by eye. The artifact is not a black box either.
- **Round-trip fidelity** — export → reload → identical predictions. The loop between training and deployment closes inside the lab's own scope.

`onnx-export-rs` is a practical fit: inference-only export, `Gemm` + `Sigmoid` for binary logistic models, `f32` weights. Well within the operator set of a one-hidden-layer MLP.

## Prior Art in This Portfolio

`mines-sm` and `mines-livive-net` are cited as **precedent, not consumer**. They demonstrate the integration skeleton this stage reuses at a much smaller scale:

- Rust core compiled to WASM
- Clean WASM ↔ JS boundary
- ONNX as the interchange format
- Browser as the runtime, no backend

The Jog stage is not feeding those projects. It is the same pattern applied to a toy model in a teaching context, so the code reads as familiar rather than as a one-off demo.

## Design Principles

1. **No magic black boxes.** Every numeric operation is rendered in the DOM or readable in source.
2. **Small enough for a Chromebook.** One hidden layer, a handful of inputs, kilobytes of weights.
3. **AI serves the narrative.** The Jog stage fills the "Trained Model" pillar; it does not replace tally-mark intuition.
4. **The artifact is inspectable too.** ONNX graph and initializers are summarized in the UI, not just downloaded.
5. **Contributors need Rust; learners do not.** The `.wasm` bundle is pre-built and committed, or produced by a single `make` target.

## Non-Goals

- Not a transformer lab. Attention and tokenizers are a future extension.
- Not a replacement for Crawl.
- Not a general ML framework. One hidden layer, one loss, one optimizer.
- Not a hosted service. Everything is client-side; the lab stays a static bundle.

## Success Criteria

In a browser with no installation, a learner can:

1. Reach the Jog view.
2. Watch a real MLP's weights update as it trains on the same 20 snippets from Crawl.
3. Trace a single forward pass from input vector to sigmoid output, number by number.
4. Export the trained weights as `.onnx`.
5. Open that file in Netron, or reload it in an ONNX Runtime Web page, and see the same predictions.

When that loop closes, "there's no model or AI code" no longer applies — the lab is where the model came from.
