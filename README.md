<p align="center">
  <a href="https://www.livive.net/">
    <img src="docs/assets/livive-banner.png" alt="Livive — interactive portfolio of games, AI/ML, vision, language, and dev tools" width="100%">
  </a>
</p>

# tc-livive-org

An inspectable, zero-dependency browser lab that makes **training vs. inference** concrete: watch a
model learn from labeled reviews, get compiled to disk, loaded into RAM, and score unseen text —
with every tally, weight, and probability rendered as plain numbers.

[![CI](https://github.com/jpeckenpaugh/tc-livive-org/actions/workflows/ci.yml/badge.svg)](https://github.com/jpeckenpaugh/tc-livive-org/actions/workflows/ci.yml)
[![Live lab](https://img.shields.io/badge/demo-tc.livive.net-blue.svg)](https://tc.livive.net/)

**▶ [Open the lab in your browser](https://tc.livive.net/)** — train on 20 reviews, watch the lookup
table form, then run a real ONNX model with the page's own dependency-free runtime.

<p align="center">
  <a href="https://tc.livive.net/">
    <img src="demos/latest/gallery/01-orientation-architecture.png" alt="tc-livive-org orientation view: the four artifacts and two processes from disk to RAM to inference" width="100%">
  </a>
</p>
<p align="center"><sub><a href="https://tc.livive.net/">Open the interactive lab</a> · <a href="https://www.livive.net/p/tc-livive-org/">Livive project page</a> · <a href="demos/latest/demo.webm">30-second walkthrough</a></sub></p>

## What it is

- **Hardware-first curriculum.** Four views walk disk vs. RAM, training vs. loading, and read-only
  inference using a 20-review sentiment dataset — no math notation required.
- **Numbers, not magic.** Token tallies, vocabulary lookups, weights, biases, and logits are written
  into the DOM as human-readable values you can inspect mid-run.
- **A real artifact at the end.** Modules 3–4 hand off to TROT and execute `models/trot.onnx`
  in-page with a hand-written ONNX reader/executor — no TensorFlow.js, Pyodide, or npm runtime.
- **Zero dependencies.** Plain HTML, CSS, and ES modules; fully offline after the first load and
  deployed as static files on GitHub Pages.
- **Actually tested.** Node unit tests in CI plus a Dockerized Playwright smoke run that drives all
  four views and regenerates the screenshots and demo recording.

## Quick start

```sh
./run.sh                          # serves http://localhost:8080
node --test tests/*.test.mjs      # unit tests (Node 22+)
```

Containerized serve and browser smoke test:

```sh
docker compose -f docker/compose.yaml up --build
./test-runner/run.sh              # Playwright smoke test; --showcase records video
```

No install step and no build: `index.html` can also be opened directly.

## Documentation

| Doc | Contents |
| --- | --- |
| [Architecture & curriculum](docs/architecture.md) | four-module journey, TROT handoff, project structure, testing |
| [Concept specification](concept_specification.md) | original sentiment-classification lab and Crawl/Walk/Jog ladder |
| [Reframed design](reframed.md) | the four artifacts/processes and the disk → RAM story |
| [Spec rev 2](spec_rev_2.md) | 3-phase journey from a 1-neuron model to a multi-task head |
| [TROT chapter design](jog.md) | how the real Rust MLP and ONNX artifact enter the lab |

## Project layout

```
index.html          single-page lab: chapters, walkthrough modal
style.css           dark dashboard theme
app.js              tokenizer, train/load/infer engine, UI bindings
onnx.js             dependency-free ONNX reader + executor
onnx-data.js        generated embedded model bytes, vocab, reference probs
models/             trot.onnx, trot-vocab.json, trot-ref.json
demos/latest/       demo.webm, screenshot gallery, thumbnail
tests/              Node unit tests
test-runner/        Dockerized Playwright smoke test + showcase recorder
docker/             static-serve image and compose file
config/             default server/model paths
scripts/            build-onnx-data.mjs (regenerates onnx-data.js)
docs/               architecture doc and Livive banner
```

## License

No license has been specified for this project yet.

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/tc-livive-org)](https://getaiatlas.com/projects/jpeckenpaugh/tc-livive-org)
