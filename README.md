[![Livive](docs/assets/livive-banner.png)](https://www.livive.net/)

# Training vs. Inference — Interactive AI Learning Lab

> Demystifying "How AI Actually Works" — with zero black boxes.

**Live lab:** <https://tc.livive.net/> · **Repo:** <https://github.com/jpeckenpaugh/tc-livive-org>

![HTML5](https://img.shields.io/badge/HTML5-E34F26?logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?logo=css3&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-ES6+-F7DF1E?logo=javascript&logoColor=black)
![Dependencies](https://img.shields.io/badge/runtime%20dependencies-0-brightgreen)
![Hosting](https://img.shields.io/badge/hosting-GitHub%20Pages-222?logo=github)

An inspectable, browser-based learning lab that shows **how AI models learn and predict** by walking through the actual hardware abstractions — disk storage vs. RAM, training vs. loading, and read-only inference. Every token tally, lookup, and score is rendered directly in the DOM as plain, human-readable numbers.

## Quickstart

```bash
# Serve locally on http://localhost:8080
./run.sh
```

Or with Docker:

```bash
docker compose -f docker/compose.yaml up --build
```

Run unit tests:

```bash
node --test tests/
```

## Documentation

- [Architecture, Curriculum & TROT Integration](docs/architecture.md)
- [Configuration](config/default.json)

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/tc-livive-org)](https://getaiatlas.com/projects/jpeckenpaugh/tc-livive-org)
