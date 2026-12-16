# Demo Video Recording Checklist

Target duration: 4 minutes 30 seconds (hard limit: 5 minutes).

## Before recording

1. Start the complete stack and wait for readiness:

   ```bash
   docker compose up -d --build
   curl http://localhost:8000/api/ready
   ```

2. Warm the embedding/reranker models by running one search; do not record the first
   model download.
3. Create a clean demo account or clear browser local storage.
4. Prepare `demo-a.pdf`, `demo-b.pdf`, and `demo-injection.md`.
5. Open these tabs:
   - application: `http://localhost:8000`
   - readiness: `http://localhost:8000/api/ready`
   - Prometheus targets: `http://localhost:9090/targets`
   - Prometheus alerts: `http://localhost:9090/alerts`
6. Hide `.env`, API keys, browser bookmarks and terminal history containing secrets.

## OBS settings

- Canvas: 1920x1080, 30 fps.
- Encoder: hardware encoder if available; CBR 6000-8000 Kbps.
- Audio: 48 kHz, mono/stereo, -12 dB peak, noise suppression on.
- Browser zoom: 110%.
- Terminal font: 16-18px, dark theme.
- Record desktop + microphone on separate tracks.

## Shot list

| Time | Scene | Acceptance evidence |
|---|---|---|
| 0:00-0:25 | Home page and readiness endpoint | `status=ready`, clear project one-liner |
| 0:25-1:05 | Upload one PDF | HTTP 202, `job_id`, queued status |
| 1:05-1:30 | Document list and logs | queued -> parsing -> embedding -> ready |
| 1:30-2:15 | Complex question | Planner/Retriever/Critic/Synthesizer trace, cited answer |
| 2:15-2:45 | Citation and metrics | `[n]` maps to chunk; latency/token/CNY visible |
| 2:45-3:10 | Multi-turn follow-up | history/pronoun resolution works |
| 3:10-3:45 | Tenant isolation | user B cannot list/search/delete user A document |
| 3:45-4:15 | PII and injection | malicious instructions flagged; PII masked; direct injection 400 |
| 4:15-4:30 | Prometheus | targets UP and alert rules loaded |

## Terminal commands for the video

```bash
docker compose ps
docker compose logs -f app
curl -i http://localhost:8000/api/ready
curl -s http://localhost:8000/metrics | grep -E "rag_(http|llm|ingestion)"
```

Do not show `docker compose config`; it expands `.env` and can print API keys.

## Narration outline

- 0:00: "This is an enterprise Agentic RAG system with evidence-backed answers."
- 0:25: "Uploads are asynchronous and retryable; the API returns immediately."
- 1:30: "The graph plans, retrieves, critiques and only then synthesizes."
- 2:15: "Citations are programmatically validated; uncited answers fail closed."
- 3:10: "Tenant and owner filters are applied to SQL, BM25 and vector search."
- 3:45: "Sensitive identifiers are masked and retrieved text is treated as untrusted data."
- 4:15: "Prometheus tracks latency, failures, tokens and estimated RMB cost."

## Post-production

- Cut dead time while models load or files upload.
- Add captions for the six evidence checkpoints.
- Blur account names or API keys if they appear.
- Export MP4 (H.264/AAC), name it `agentic-rag-demo-4m30s.mp4`.
- Keep total duration under 5:00 and upload the file to the repository release assets
  rather than committing a large binary.
