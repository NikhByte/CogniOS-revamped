# BlackBox

Flight recorder for the laptop: shows what happened in the 30 minutes before a crash or freeze.

- `recorder.py`: reads the last 30 minutes of `layer1_sys` from `cognios_telemetry.db`. BlackBox keeps no telemetry copy of its own.
- `heartbeat.py`: updates a one-row heartbeat table while the daemon runs. On startup it checks for a missing clean shutdown and reads the previous boot's journal to spot a crash.
- `replay.py`: finds CPU, memory, disk and swap spikes, memory leaks, zombie build-up and overheating, and builds the timeline.
- `nl_query.py`: answers questions about the timeline. Works offline; an AI provider only improves the wording.

```bash
.venv/bin/python -m blackbox.nl_query "Why did my system crash?"   # one question
.venv/bin/python -m blackbox.nl_query                              # interactive
```

Settings live in `config.py` (`BLACKBOX_*`).
