# AegisRAG deployment guide

## Services and responsibility

- **React + Vite:** student workspace and sign-in, hosted as static files on Cloudflare Pages Free.
- **Supabase Auth:** verifies each student's identity and issues signed access tokens.
- **FastAPI:** runs on the supervised Windows pilot host and validates each student's identity.
- **Supabase PostgreSQL:** document/conversation ownership registry and LangGraph checkpoint persistence.
- **Chroma:** document vectors on the laptop's persistent D: drive; each query filters by owner.
- **BM25:** in-process lexical indexes kept separately per owner.
- **Gemini:** hosted answer generation; the API key stays in the laptop's private `.env`.
- **ngrok Free:** stable HTTPS tunnel to the laptop API without router port forwarding or a credit card.

Project ref: `zapwnwhpxvcqjfofiwlw` (Mumbai, `ap-south-1`).

## Recommended cardless pilot

Follow [CARDLESS_PILOT_DEPLOYMENT.md](./CARDLESS_PILOT_DEPLOYMENT.md) for the Windows PowerShell, Supabase, ngrok and Cloudflare Pages steps.

Chroma stays on the laptop's local disk. Supabase stores identity, metadata and graph checkpoints, so those records remain after API/ngrok restarts. Back up the Chroma folder separately.

## Supabase settings

Use the dedicated AegisRAG project only, not LearnSpaceAI.

- Configure Google OAuth in Authentication > Providers.
- Add the exact Cloudflare Pages URL to Supabase Authentication > URL Configuration.
- Set the Supabase Site URL to the Pages URL.
- Use the AegisRAG project's TLS-enabled Session pooler URL in the laptop's private `.env` file.
- Do not commit database passwords, Google client secrets or Gemini keys.

The migration `supabase/migrations/20261220153618_aegisrag_owner_registry.sql` has been applied and verified. It creates `aegis_documents` and `aegis_conversations` with RLS policies tied to `auth.uid() = owner_id`.

## ngrok browser-warning handling

The frontend sets `VITE_NGROK_SKIP_BROWSER_WARNING=true` for the cardless pilot. The API client sends the `ngrok-skip-browser-warning` header, and FastAPI permits that header during CORS preflight. The ngrok authtoken belongs only in the laptop's local ngrok configuration, never in frontend variables or GitHub.

## Free-plan limits

- ngrok Free has 1 GB/month outbound data and 20,000 HTTP/S requests/month. The API is offline when the laptop or ngrok agent is offline.
- Cloudflare Pages hosts the static frontend only.
- Supabase Free has a 500 MB database, 1 GB file storage and 5 GB egress. Projects may pause after a week of low activity, and the Free plan does not include paid-plan automatic backup guarantees.
- Gemini Free quotas are model-specific and shared among students using the same key. Free-tier content may be used to improve Google's products.
- The laptop is a single point of failure. This route is for a supervised pilot, not a 24/7 university-wide production service.

## Pilot acceptance checklist

- [ ] Google OAuth sign-in, sign-out and session refresh work.
- [ ] Two test users can independently sign in.
- [ ] User A cannot list, search, retrieve, delete or continue User B's documents/conversations.
- [ ] Chroma records remain on D: after FastAPI and ngrok restart.
- [ ] The ngrok Free URL remains the same after ngrok restarts.
- [ ] Chroma and PostgreSQL backups have been created and tested separately.
- [ ] Run a controlled 5–10 student pilot and concurrent-load test before wider access.
- [ ] Publish acceptable-use, privacy, retention and contact information before collecting student material.

## Known boundary

The application code, owner-isolation schema, and deployment instructions are in the feature branch. The Cloudflare Pages site and ngrok endpoint still need to be created; no public API has been deployed. Authenticated remote MCP is not configured.
