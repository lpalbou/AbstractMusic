# AbstractMusic Documentation

AbstractMusic provides model-agnostic remote and local music/audio generation primitives for the
AbstractFramework ecosystem. The base install stays lightweight; platform extras add local model
runtimes for Apple or GPU machines.

Core docs:

- [Getting started](getting-started.md): install profiles, first generations, CLI and REPL basics.
- [REPL guide](repl.md): the interactive shell, engines vs models, downloads, duration limits.
- [Architecture](architecture.md): components, runtimes, discovery, and the design boundaries.
- [API](api.md): `MusicManager`, request fields, text planning, discovery, and backend kinds.
- [Models](models.md): the reviewed model catalog, licences, and precision policy.
- [FAQ](faq.md): recurring questions and limits.
- [Troubleshooting](troubleshooting.md): symptoms, checks, and fixes.
- [Release process](release.md): version source, preflight, and publishing.

Topic deep dives:

- [MiniMax-Music3](minimax-music3.md): songs with sung vocals or instrumentals up to 6 minutes
  from lyrics and a description: install, weights download, writing lyrics, instrumental pieces,
  runtimes and devices, memory modes, measured performance, limits, and licence conditions. Read
  it after Getting started when you want local songs with vocals.

For AI agents:

- [Agent skill `abstractmusic`](https://github.com/lpalbou/AbstractMusic/blob/main/skills/abstractmusic/SKILL.md):
  an operating guide that teaches agents to choose a backend, install it, and generate music with
  AbstractMusic.

Engineering docs:

- [Backlog overview](backlog/overview.md)
- [Architecture decisions](adr/README.md)
