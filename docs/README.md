# AbstractMusic Documentation

AbstractMusic provides model-agnostic remote and local music and audio generation for the
AbstractFramework ecosystem. Every model is described by one typed capability object that decides
what happens to a request; there is no default engine, and environment variables carry credentials
only. The base install stays lightweight; extras add local model runtimes for Apple or GPU machines.

Core docs:

- [Getting started](getting-started.md): install, credentials, choosing an engine, first
  generations from the CLI and Python, the REPL.
- [Capabilities](capabilities.md): the capability object, querying it (`abstractmusic models`,
  `find_models`, `decide_request`), evidence labels, and the generated capability matrix. Read it
  before choosing a model.
- [REPL guide](repl.md): the interactive shell, engines vs models, downloads, duration limits.
- [Architecture](architecture.md): components, the capability layer, the request lifecycle,
  runtimes, discovery, and the design boundaries.
- [API](api.md): `MusicManager`, request fields, the registry, text planning, the AbstractCore
  plugin, the CLI output and error contract, and the backend kinds.
- [Models](models.md): each model in prose, licences, and precision policy.
- [FAQ](faq.md): recurring questions and limits.
- [Troubleshooting](troubleshooting.md): every refusal and error you can meet, with its fix.
- [Release process](release.md): version source, preflight, real-model checks, and publishing.

Topic deep dives:

- [MiniMax-Music3](minimax-music3.md): songs with sung vocals or instrumentals up to 6 minutes
  from lyrics and a description: install, weights download, writing lyrics, instrumental pieces,
  short lyrics and the end of the song, runtimes and devices, memory modes, measured performance,
  how closely requests are followed, limits, and licence conditions. Read it after Getting started
  when you want local songs with vocals.

For AI agents:

- [Agent skill `abstractmusic`](https://github.com/lpalbou/AbstractMusic/blob/main/skills/abstractmusic/SKILL.md):
  an operating guide that teaches agents to choose a model from its capabilities, install it, and
  generate music with AbstractMusic.

Engineering docs:

- [Backlog overview](backlog/overview.md)
- [Architecture decisions](adr/README.md)
