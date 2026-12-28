# OS Doctor

Answers "why is my laptop slow right now?". It checks system pressure every few seconds, writes an alert when something is wrong, and explains it in plain English.

- `featuring.py`: turns the latest telemetry rows into 24 features, and wraps the Rust pressure rules (`StatefulKernelGuardrails`).
- `detector.py`: runs those rules plus a baseline learned on this machine (`HostBaseline`, rolling median and IQR). Learned alerts stay off until about an hour of samples is collected, and need a related pressure signal to be high too.
- `culprit.py`: finds the process doing the most disk I/O when an alert fires.
- `explain.py`: rule-based issue, cause and suggested action, always available offline.
- `llm_layer.py`: writes one diagnosis per alert. If a provider is available (Groq, Gemini or a local Ollama), it only improves the wording.
- `alerts_db.py`: the `alerts` table, plus a one-time import of the old `os_doctor/alerts.db`.

Alerts and diagnoses are tables in `cognios_telemetry.db`. The learned baseline is saved in `os_doctor/baseline.json`. Settings live in `config.py` (`OS_DOCTOR_*`).
