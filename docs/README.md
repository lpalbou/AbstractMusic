# AbstractMusic Documentation

AbstractMusic provides model-agnostic remote and local music and audio generation for the
AbstractFramework ecosystem. Every model is described by one typed capability object that decides
what happens to a request; there is no default engine, and environment variables carry credentials
only. The base install stays lightweight; extras add local model runtimes for Apple or GPU machines.
Version 0.5.0 adds a local web page to try every model (`abstractmusic webui`), typed request
fields for styles, the instrumental switch, tempo, key and time signature, and composition plans on
every song model; 0.4.0 added two song backends under permissive licences, ACE-Step 1.5 (MIT) and
HeartMuLa (Apache-2.0), on the package's own PyTorch runtimes. The [changelog](https://github.com/lpalbou/AbstractMusic/blob/main/CHANGELOG.md)
lists each changed call with what to do instead.

Core docs:

- [Getting started](getting-started.md): install, credentials, choosing an engine, first
  generations from the CLI and Python, the REPL.
- [Web UI](webui.md): `abstractmusic webui`, the local page that lists the runnable models with
  their state, builds a form per model from its capability record, downloads weights on request
  and generates; its HTTP routes and the three modules behind it.
- [Capabilities](capabilities.md): the capability object, querying it (`abstractmusic models`,
  `find_models`, `decide_request`), evidence labels, and the generated capability matrix. Read it
  before choosing a model.
- [REPL guide](repl.md): the interactive shell, engines vs models, refused requests, downloads,
  duration defaults and limits.
- [Architecture](architecture.md): components, the capability layer, the request lifecycle,
  runtimes, discovery, and the design boundaries.
- [API](api.md): `MusicManager`, request fields, the registry, text planning, the AbstractCore
  plugin, the CLI output and error contract, and the backend kinds.
- [Models](models.md): each model in prose, licences, and precision policy.
- [FAQ](faq.md): recurring questions and limits.
- [Troubleshooting](troubleshooting.md): the refusals and errors you can meet, each with its fix,
  including the MiniMax-Music3, HeartMuLa and ACE-Step 1.5 ones.
- [Release process](release.md): version source, preflight, real-model checks, the documentation
  files to update, and publishing.

Topic deep dives:

- [MiniMax-Music3](minimax-music3.md): songs with sung vocals or instrumentals up to 6 minutes
  from lyrics and a description: install, weights download, writing lyrics, instrumental pieces,
  short lyrics and the end of the song, runtimes and devices, memory modes, measured performance,
  how closely requests are followed (what was measured and what was not), limits, and licence
  conditions. Read it after Getting started
  when you want local songs with vocals.
- [ACE-Step 1.5](acestep15.md): MIT songs with sung vocals or instrumentals from 10 s to 10 minutes
  from a caption, lyrics and optional tempo, key and time signature, on AbstractMusic's own PyTorch
  runtime: install, the 6.3 GB download, first song, caption and lyrics, instrumental pieces,
  duration, seeds, settings (steps, shift, DCW), devices and precision, measured performance,
  metadata, limits, AbstractCore keys and licence.
- [HeartMuLa](heartmula.md): Apache-2.0 songs with sung vocals or instrumentals up to 8 minutes
  from style tags and lyrics, on AbstractMusic's own PyTorch runtime: install, the 22.4 GB weights
  download (model, codec, tokenizer), first song, tags and lyrics, instrumental pieces, duration and
  early end, seeds, settings, devices and precision, memory modes, measured performance, metadata,
  limits, AbstractCore keys and licence.

For AI agents:

- [Agent skill `abstractmusic`](https://github.com/lpalbou/AbstractMusic/blob/main/skills/abstractmusic/SKILL.md):
  an operating guide that teaches agents to choose a model from its capabilities, install it, and
  generate music with AbstractMusic.

Engineering docs:

- [Backlog overview](backlog/overview.md)
- [Architecture decisions](adr/README.md)
