# AegisRAG deployment guide

## Services and responsibility

- **React + Vite:** student workspace and sign-in.
- **Supabase Auth:** verifies the student's identity and issues signed access tokens.
- **FastAPI:** validates user identity and attaches the verified user ID to each protected operation.
- **Supabase PostgreSQL:** document/conversation ownership registry and LangGraph checkpoint persistence.
- **Chroma:** vector storage on the API VM's persistent Docker volume; retrieval always applies owner filters.
- **BM25:** in-process lexical indexes kept separately per owner.
- **Gemini:** hosted answer generation; the API key is server-only.

Project ref: `zapwnwhpxvcqjfofiwlw` (Mumbai, `ap-south-1`).

**Free deployment profile:** see [FREE_TIER_DEPLOYMENT.md](./FREE_TIER_DEPLOYMENT.md) for the $0/month pilot using Oracle Cloud Always Free, Cloudflare Pages Free, Supabase Free and Google AI Studio Gemini Free. It includes Google OAuth mode so a custom SMTP provider is not required.

## 1. Supabase dashboard settings

1. Open the dedicated AegisRAG project. Do not use the LearnSpaceAI project.
2. For the no-cost public pilot, configure **Google OAuth** in Authentication > Providers. The frontend supports this with `VITE_AUTH_GOOGLE_ONLY=true`.
3. Configure the Google OAuth Client ID/Secret in Supabase and add the Supabase callback URL to Google's Authorized redirect URIs. Follow [Supabase's Google provider guide](https://supabase.com/docs/guides/auth/social-login/auth-google).
4. Set the Supabase Site URL to the frontend's final HTTPS origin and add only the exact production/local redirect URLs.
5. In Project Settings > Database, set a strong database password. Do not put it in GitHub or paste it into chat.
6. From the Connect panel, copy the **session pooler** connection string for the region and include `sslmode=require`. Put it into the API host's private `DATABASE_URL` environment variable.

The application accepts asymmetric Supabase JWTs (verified through JWKS) and legacy HS256 access tokens (verified online through Supabase Auth's `/auth/v1/user`). Do not enable custom JWT secrets outside the project's signing configuration.

## 2. Database schema

Migration file:
`supabase/migrations/20261220153618_aegisrag_owner_registry.sql`

This migration has been applied to the dedicated AegisRAG project and verified. It creates:

- `public.aegis_documents`
- `public.aegis_conversations`

Both tables have RLS enabled. Policies restrict rows to `auth.uid() = owner_id`. LangGraph checkpoint tables are created by `PostgresSaver.setup()` at API startup and are not exposed to anon/authenticated Data API roles.

## 3. Production API environment

Set these values through the VM's private `.env.production` file:

- `AEGIS_ENV=production`
- `AEGIS_AUTH_MODE=supabase`
- `SUPABASE_URL`
- `SUPABASE_PUBLISHABLE_KEY`
- `DATABASE_URL` (TLS session-pooler string; secret)
- `AEGIS_CORS_ORIGINS` (exact frontend HTTPS origin; no wildcard)
- `GOOGLE_API_KEY` (secret; use a Gemini Free-tier key without billing for the no-cost pilot)
- `AEGIS_CHROMA_PATH=/data/chroma`

Never put the database password, Gemini key, or Supabase secret/service-role key into a `VITE_*` variable. The browser needs only the Supabase URL, publishable key and API URL.

## 4. Build and run the API container

Build:

```bash
docker build -t aegisrag-api .
```

Run locally after creating a private `.env.production` file:

```bash
docker volume create aegisrag-data
docker run --rm -p 8000:8000 --env-file .env.production --mount type=volume,source=aegisrag-data,target=/data aegisrag-api
```

The app uses `/api/v1/health/ready` as its readiness endpoint. The first startup can take time because the embedding model and Cross-Encoder may need to download.

For the no-cost public pilot, use `docker-compose.oci.yml` and `Caddyfile`. The API is not exposed directly; Caddy handles HTTPS on ports 80/443. Keep one API instance and one Uvicorn worker because Chroma and the BM25 cache are local to that instance.

## 5. Deploy the frontend

The free static deployment uses Cloudflare Pages:

- Root directory: `frontend`
- Build command: `npm run build`
- Build output directory: `dist`
- Node.js: 24

Configure the public Vite values in the Pages project:

- `VITE_API_BASE_URL=https://YOUR_API_HOST`
- `VITE_SUPABASE_URL=https://zapwnwhpxvcqjfofiwlw.supabase.co`
- `VITE_SUPABASE_PUBLISHABLE_KEY=...`
- `VITE_AUTH_GOOGLE_ONLY=true`

The Google-only mode is designed for the free public pilot, avoiding dependence on Supabase's restricted default email sender. If you choose email/password authentication instead, a properly configured custom SMTP provider is required for confirmation and password recovery.

## 6. Important data migration note

Older local Chroma records that were created before `owner_id` metadata was introduced are not visible to authenticated users because retrieval filters fail closed. Re-upload those source files after signing in to build correctly owned chunks. Do not remove the old storage folder until you have confirmed that the new documents are indexed and checked.

## 7. Free-plan availability and recovery

The dedicated AegisRAG Supabase project is on the Free plan. It has fixed database, storage, egress and usage quotas; projects can be paused after a period of low activity, and the Free plan does not provide paid-plan automatic backup guarantees. Keep tested off-site PostgreSQL exports and separate Chroma-volume backups. Check the current [Supabase pricing and usage limits](https://supabase.com/pricing) before inviting students.

Oracle Always Free compute is quota- and capacity-limited. Oracle may reclaim idle Always Free VMs when its documented 7-day CPU/network/memory conditions are met. The service has no high-availability SLA on the single-VM pilot profile. Read the [Oracle Always Free resource rules](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm).

Gemini Free is a developer tier, not a privacy-preserving enterprise service. Google's current pricing page states that Free-tier content may be used to improve Google products. Do not process confidential student records or unpublished institutional material through this tier without documented approval. Free model quotas are variable and shared at the Google AI Studio project level.

## 8. Release acceptance checklist

- [ ] Google OAuth sign-in, sign-out and session refresh work against the AegisRAG Supabase project.
- [ ] Two test users can independently sign in.
- [ ] User A cannot list, search, retrieve, delete or continue User B's documents/conversations.
- [ ] Uploading identical content as two users creates separate owner-scoped records.
- [ ] PostgresSaver starts using the TLS pooler URL and graph conversations survive API restarts.
- [ ] Chroma records survive container restart because `/data` is persistent.
- [ ] Full backend test suite and frontend build pass in CI.
- [ ] Verify provider logs, rate limits, file-size limits, model/provider failure handling and readiness.
- [ ] Test database backup and restore from a real backup.
- [ ] Run a controlled 5–10 student pilot and concurrent-load test before general access.

## Known boundary

The feature branch contains the application code, schema and deployment recipe, but there is not yet a live API/frontend deployment or evidence from a two-user live acceptance test. The free VM profile is single-instance; it is not a horizontally scalable or high-availability service. The local stdio MCP server is intentionally disabled in `AEGIS_ENV=production`; authenticated remote MCP is not configured.
