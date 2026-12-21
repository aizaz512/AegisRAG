# AegisRAG — zero-monthly-cost student pilot

**Target recurring hosting cost: $0/month.** This runbook uses only free/Always Free resources and deliberately avoids Render paid instances, Vercel Pro, Supabase Pro, a paid domain, and paid Gemini billing.

> **Important capacity boundary:** this is a low-cost public pilot profile, not a promise of reliable service for every student at a university. It is a single API VM with no high availability, the Supabase Free database has a small quota, and the Gemini Free tier has variable shared limits. Do not announce unrestricted access to all students until the pilot has been load-tested and the institution has approved the data/privacy model.

## 1. Free stack

| Layer | Free service | Responsibility | Important limit |
|---|---|---|---|
| Web frontend | Cloudflare Pages Free | Hosts the built React/Vite static files | Static asset requests are free; Pages Free currently allows 500 builds/month and one concurrent build. |
| Login and application metadata | Existing AegisRAG Supabase Free project | Google OAuth, PostgreSQL ownership registry, LangGraph checkpoints | Free database/storage/egress quotas; projects can pause after a week of low activity; automatic backups are not included. |
| Python API and vector storage | Oracle Cloud Infrastructure Always Free Ampere A1 VM | Runs the Docker API, CPU embeddings, ChromaDB and Caddy HTTPS proxy | Up to 2 OCPUs and 12 GB RAM in the home region; 200 GB total Always Free block storage. Idle instances can be reclaimed. |
| Answer generation | Google AI Studio Gemini Free tier | Generates grounded answers from retrieved passages | Model-specific quotas are shared by the API project, can change, and are not guaranteed. Google does not guarantee Free Tier access for every AI Studio project/account; check the live rate-limit dashboard before opening sign-up. Free-tier content may be used to improve Google's products. |

Sources and current limits:
- Oracle Always Free resources: https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm
- Oracle account signup and Free Tier: https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier.htm
- Supabase pricing: https://supabase.com/pricing
- Cloudflare Pages limits: https://developers.cloudflare.com/pages/platform/limits/
- Gemini API pricing and terms: https://ai.google.dev/gemini-api/docs/pricing
- Gemini live rate-limit dashboard: https://aistudio.google.com/rate-limit

### Never enable billing

1. Keep the Oracle tenancy on the Free Tier. Select only resources explicitly marked **Always Free Eligible**.
2. Do not upgrade the Oracle account to Pay As You Go. Do not create trial-only resources.
3. Do not attach a billing account to the Google AI Studio project. The API should return a quota error rather than incur paid usage after the free quota is reached. Some accounts/projects may not be eligible for Free Tier access at all; if AI Studio shows that Free Tier is unavailable, leave billing disabled and do not launch model-backed public access until an eligible zero-cost option is available.
4. Keep Supabase on Free.
5. Do not add Workers/Pages Functions, paid custom domains, paid email services, or paid add-ons for this deployment.
6. Before creating any cloud resource, check the console's displayed estimate. If it shows a non-zero recurring charge or the resource is not clearly labelled free, stop and do not create it.

Oracle generally requires a phone number and a credit/debit card for account verification. Oracle says the card is not charged unless the account is upgraded. If you do not have a card accepted by Oracle, do not use a workaround or create duplicate accounts; a reliable always-on public Docker host is not available from the remaining free PaaS options for this current Python/Chroma workload.

### Current free-tier ceilings (checked 21 December 2026)

| Provider | Published free allowance relevant to this design | What actually limits AegisRAG |
|---|---|---|
| Supabase Free | 50,000 monthly active users, 500 MB database, 1 GB file storage, 5 GB egress; maximum 2 active projects; inactive projects may pause after 1 week | PostgreSQL checkpoints, document registry and auth share a small database quota. The 50k MAU figure is not a promise of 50k simultaneous API users. |
| OCI Always Free | A1: 1,500 OCPU-hours + 9,000 GB-hours/month (2 OCPUs + 12 GB RAM continuously); 200 GB combined boot/block storage; 20 GB object storage; 10 TB outbound data; one 10 Mbps Flexible Load Balancer for eligible tenancies | One API VM is the compute and availability bottleneck. A1 instances may be reclaimed under the published idle policy, and home-region capacity is not guaranteed. |
| Cloudflare Pages Free | 500 builds/month, one concurrent build, 20,000 site files, max 25 MiB per asset | It only serves the static React files. It does not run the Python API or the RAG inference stack. |
| Gemini API Free | Model-specific request/token quotas displayed in AI Studio; limits vary by model and project | All students share the same Google AI Studio project quota. When it is exhausted, generation must fail safely until the quota resets. |

Official current limits: [Supabase plans](https://supabase.com/pricing), [Oracle Always Free resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm), [Cloudflare Pages limits](https://developers.cloudflare.com/pages/platform/limits/), [Gemini API pricing and free-tier terms](https://ai.google.dev/gemini-api/docs/pricing).

These are provider ceilings, not an app capacity estimate. The number of students AegisRAG can serve depends on document volume, query patterns, CPU inference time, database usage, and Gemini's live quotas. A load test is still required.

## 2. Architecture

```text
Student browser
    |
    +---- Cloudflare Pages (React + Vite, HTTPS)
    |          |
    |          +---- Supabase Auth (Google OAuth)
    |          |
    |          +---- HTTPS API URL
    |                    |
    |              DuckDNS free subdomain
    |                    |
    |              Caddy reverse proxy (TLS)
    |                    |
    |              FastAPI on Oracle A1 VM
    |                    |
    |              ChromaDB on persistent Docker volume
    |                    |
    |              Sentence Transformers + BM25 + RRF
    |                    |
    |              Cross-Encoder + LangGraph
    |                    |
    |              Gemini Free API
    |
    +---- Supabase PostgreSQL
               +---- document/conversation ownership
               +---- LangGraph checkpoints
```

Only the API VM stores the Gemini key and database connection password. The browser receives only the Supabase URL, Supabase publishable key, and API URL.

## 3. Create the Always Free API VM

1. Open https://www.oracle.com/cloud/free/ and create one Oracle Free Tier account. Most signups require phone and card verification. Do not upgrade the account.
2. Choose **Mumbai** as the home region if it is available to you. The home region cannot be changed later for Always Free compute. If Mumbai has no capacity, wait and retry; do not switch to a paid shape.
3. In Compute > Instances, create an **Always Free Eligible** Ampere A1 Flex VM:
   - Shape: `VM.Standard.A1.Flex`
   - OCPUs: `2`
   - Memory: `12 GB`
   - Image: Ubuntu Server 24.04 ARM64 (or the current Ubuntu ARM64 image marked Always Free Eligible)
   - Boot volume: use the default 50 GB if it is shown as Always Free
   - Assign a public IPv4 address only if the console confirms the complete VM/network configuration remains $0.00. If a public IP is not explicitly free or the price is unclear, stop before creating it; do not accept a non-zero estimate. Oracle includes one 10 Mbps Always Free Flexible Load Balancer for eligible tenancies, but its public entry-point setup needs a separate configuration rather than assuming the VM IP is free. Oracle's published A1 allowance is 1,500 OCPU-hours and 9,000 GB-hours per month (equivalent to 2 OCPUs and 12 GB continuously); the VM must stay within both quotas.
4. Create or select a public subnet with an internet gateway. In the security list/network security group, allow:
   - TCP 22 from **your own current public IP only**.
   - TCP 80 from `0.0.0.0/0` for HTTP-to-HTTPS redirect and certificate validation.
   - TCP 443 from `0.0.0.0/0` for HTTPS API traffic.
   - Do **not** expose port 8000 publicly.
5. Download the SSH private key and keep it private. Do not upload it to GitHub or send it in this chat.
6. If Oracle shows an out-of-capacity error, wait and retry in another availability domain in the same home region. Do not upgrade the account to bypass capacity.

**Oracle idle-resource warning:** Oracle may reclaim an Always Free compute instance if, across a 7-day period, CPU 95th-percentile utilization is below 20%, network utilization is below 20%, and (for A1) memory utilization is below 20%. Do not generate artificial traffic to defeat reclamation. A single VM also has no high-availability guarantee. This is another reason this profile is only suitable for a pilot.

## 4. Give the API a free HTTPS hostname

A purchased domain is not needed for the pilot.

1. Open https://www.duckdns.org/ and sign in.
2. Create a free subdomain, for example `aegisrag-api`.
3. Point its IPv4 address to the Oracle VM's public IPv4 address.
4. Wait for DNS to resolve. From your computer, check:
   ```powershell
   nslookup aegisrag-api.duckdns.org
   ```
5. In the project root on the VM, create a private `.env` file for Docker Compose interpolation:
   ```bash
   printf 'AEGIS_API_HOST=aegisrag-api.duckdns.org\nCADDY_ACME_EMAIL=YOUR_EMAIL_ADDRESS\n' > .env
   chmod 600 .env
   ```
   Replace the sample hostname and email. Do not commit this file.

Caddy obtains and renews the TLS certificate automatically. This requires the DuckDNS hostname to resolve to the VM and inbound ports 80 and 443 to be reachable.

## 5. Install Docker and get the project

Connect from Windows PowerShell (replace the VM address and key path):

```powershell
ssh -i "$env:USERPROFILE\.ssh\aegisrag-oci.key" ubuntu@YOUR_VM_PUBLIC_IP
```

On the Ubuntu VM:

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
newgrp docker
docker version
docker compose version
```

Clone the production-readiness branch:

```bash
git clone --branch feature/aegisrag-production-readiness https://github.com/aizaz512/AegisRAG.git
cd AegisRAG
```

Create the private API environment file:

```bash
cp .env.production.example .env.production
chmod 600 .env.production
nano .env.production
```

Set the following values in `.env.production`:

```dotenv
AEGIS_ENV=production
AEGIS_AUTH_MODE=supabase
SUPABASE_URL=https://zapwnwhpxvcqjfofiwlw.supabase.co
SUPABASE_PUBLISHABLE_KEY=sb_publishable_p3klGCZTW52Z4iNpRAf5Gg_doSNAVWU
DATABASE_URL=YOUR_TLS_SESSION_POOLER_URL
AEGIS_CORS_ORIGINS=https://YOUR_CLOUDFLARE_PAGES_PROJECT.pages.dev
AEGIS_CHROMA_PATH=/data/chroma
AEGIS_MAX_UPLOAD_MB=20
AEGIS_REQUEST_BODY_MAX_MB=22
AEGIS_MAX_DOCUMENTS_PER_USER=10
AEGIS_MAX_CHUNKS_PER_USER=2000
AEGIS_MAX_GLOBAL_CHUNKS=20000
AEGIS_RATE_LIMIT_PER_MINUTE=5
GOOGLE_API_KEY=YOUR_GEMINI_FREE_TIER_KEY
GEMINI_MODEL=gemini-3.5-flash-lite
AEGIS_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
AEGIS_CHROMA_COLLECTION=aegis_knowledge
AEGIS_CHUNK_SIZE=800
AEGIS_CHUNK_OVERLAP=120
```

Before copying `DATABASE_URL`, open the AegisRAG project dashboard > Project Settings > Database. Set a strong database password (or reset it if you have not yet created one), then use the project's **Connect** panel and choose the **Session pooler** connection string. Ensure TLS/SSL is required. Keep the full URL private; it contains the database password.

Never use the LearnSpaceAI Supabase project. Never use a Supabase service-role/secret key in a browser variable.

For Google AI Studio, create a key in a project without billing enabled. The Free tier is not a suitable destination for confidential student data: its terms state that content can be used to improve Google products. For the pilot, use public course notes or materials the uploader is allowed to share, and obtain institutional/privacy approval before accepting personal, confidential, graded, or unpublished university material.

## 6. Configure free Google sign-in in Supabase

The standard Supabase email sender has restrictive delivery limits and is not suitable for open student registration. The free deployment therefore uses Google OAuth only. This avoids requiring a paid SMTP service.

1. Open Google Cloud Console: https://console.cloud.google.com/
2. Create/select a project and configure the OAuth consent screen with the app name and support email.
3. Create an OAuth Client ID for a Web application.
4. In Supabase Dashboard > Authentication > Providers > Google, enable Google and copy the callback URL shown there.
5. In Google Cloud Console, add that exact Supabase callback URL under **Authorized redirect URIs**.
6. Copy the Google OAuth Client ID and Client Secret into the Supabase Google provider settings. Keep the Client Secret private.

**Important for public student access:** in Google Cloud Console > Google Auth Platform > Audience, set the External app's publishing status to **In production** before opening sign-up. Google's Testing status is limited to 100 listed test users. This app should request only the basic identity scopes `openid`, `email` and `profile`; it must not request Gmail, Drive or other sensitive scopes. Google says basic identity-only apps do not need sensitive/restricted-scope verification, but brand verification is needed to display your chosen app name/logo and requires ownership verification of the domains used. Without an owned domain, do not claim brand verification; the sign-in consent screen may show limited/unverified branding. See Google's [app audience](https://support.google.com/cloud/answer/15549945) and [OAuth app state](https://developers.google.com/identity/protocols/oauth2/production-readiness/overview) guidance.

7. In Supabase Authentication > URL Configuration:
   - Site URL: `https://YOUR_CLOUDFLARE_PAGES_PROJECT.pages.dev`
   - Redirect allowlist: add the exact production Pages URL and local development URL only.
8. Save the provider settings and test with a separate Google account.

Google OAuth setup guide: https://supabase.com/docs/guides/auth/social-login/auth-google

## 7. Run the API and HTTPS proxy

Make sure these files exist in the repository:
- `docker-compose.oci.yml`
- `Caddyfile`
- `.env` (the Compose-only host settings)
- `.env.production` (private API secrets)

Build for the VM's ARM64 architecture and start:

```bash
docker compose --env-file .env -f docker-compose.oci.yml up -d --build
docker compose --env-file .env -f docker-compose.oci.yml ps
docker compose --env-file .env -f docker-compose.oci.yml logs -f api
```

The first build and first API start can take several minutes because CPU PyTorch, Python packages and Hugging Face models are downloaded. The Docker image uses one Uvicorn worker deliberately: Chroma and the BM25 cache are local to the one API instance.

Check the API:

```bash
curl -fsS https://aegisrag-api.duckdns.org/api/v1/health
curl -fsS https://aegisrag-api.duckdns.org/api/v1/health/ready
```

The API must not be reachable directly on public port 8000. Only Caddy publishes ports 80/443.

## 8. Deploy the frontend to Cloudflare Pages Free

1. Open https://dash.cloudflare.com/ and select Workers & Pages > Create > Pages > Connect to Git.
2. Select the AegisRAG GitHub repository and the production-readiness branch for the pilot.
3. Use these build settings:
   - Root directory: `frontend`
   - Framework preset: Vite (or None)
   - Build command: `npm run build`
   - Build output directory: `dist`
   - Node version environment variable: `NODE_VERSION=24`
4. Add these build environment variables:
   - `VITE_API_BASE_URL=https://YOUR_DUCKDNS_SUBDOMAIN.duckdns.org`
   - `VITE_SUPABASE_URL=https://zapwnwhpxvcqjfofiwlw.supabase.co`
   - `VITE_SUPABASE_PUBLISHABLE_KEY=sb_publishable_p3klGCZTW52Z4iNpRAf5Gg_doSNAVWU`
   - `VITE_AUTH_GOOGLE_ONLY=true`
5. Start the Pages deployment. Copy the final `*.pages.dev` production URL.
6. Update `AEGIS_CORS_ORIGINS` in the API's `.env.production` to that exact Pages URL, then restart the API.
7. Add the final Pages URL to the Supabase Site URL and redirect allowlist.
8. Test Google sign-in, upload one small public test document, retrieve it, and verify that a second account cannot see or search the first account's document.

Cloudflare's build output must be `dist`; the API is hosted separately on the Oracle VM. Do not configure the React build to include `GOOGLE_API_KEY`, `DATABASE_URL`, a service-role key, or any secret.

## 9. Backups and recovery

Supabase Free does not provide the same automatic backup/retention guarantees as a paid plan. Chroma is also stored separately from PostgreSQL. A database export alone is not a complete AegisRAG backup.

At minimum, after document uploads and before deployments:

1. Back up the Chroma volume. From the project directory on the VM:
   ```bash
   mkdir -p "$HOME/aegisrag-backups"
   docker run --rm -v aegisrag_data:/data:ro -v "$HOME/aegisrag-backups:/backup" alpine:3.22 \\
     tar -C /data -czf "/backup/chroma-$(date -u +%F-%H%M).tar.gz" chroma
   ```
2. Export the Supabase PostgreSQL database with the PostgreSQL 17 client. From the VM:
   ```bash
   docker run --rm --env-file .env.production postgres:17-alpine \\
     sh -c 'pg_dump --no-owner --no-acl "$DATABASE_URL"' \\
     > "$HOME/aegisrag-backups/supabase-$(date -u +%F-%H%M).sql"
   ```
3. Copy the backups off the VM into a separate trusted location. OCI Object Storage has an Always Free allowance, but create a bucket only if the console labels it Always Free and its estimate remains $0.
4. Test restoration into a separate test database and a separate Chroma volume before relying on the backups.

Never keep the only backup on the same VM as the live database/vector data. Do not commit backups or secret files to GitHub.

## 10. Pilot launch checklist

- [ ] Oracle VM and all attached resources show Always Free and $0.00 estimated cost.
- [ ] No Oracle Pay As You Go upgrade and no Gemini billing account.
- [ ] Caddy HTTPS is valid and the API port 8000 is not public.
- [ ] Supabase Google provider and production redirect allowlist are configured.
- [ ] Cloudflare Pages production build succeeds.
- [ ] API and frontend use the same exact production origin and CORS is restricted.
- [ ] Two separate students can register and sign in.
- [ ] Student A cannot list, search, retrieve, delete or continue Student B's documents/conversations.
- [ ] API, database and Chroma survive container/VM restart.
- [ ] Postgres and Chroma backups have been restored successfully in a test environment.
- [ ] Run a controlled 5–10 student pilot and a concurrent-load test before inviting more users.
- [ ] Publish acceptable-use, privacy, data-retention and contact information before collecting student content.

## 11. What this free setup cannot promise

- No uptime SLA, automatic failover, multi-region service or guaranteed capacity.
- No unlimited student concurrency. The API is one CPU VM and Google Gemini quotas are shared across all students using the same key/project.
- Document uploads are capped by default at 10 documents and 2,000 chunks per student, plus 20,000 chunks across the shared Chroma collection. These guardrails are configurable; they do not replace monitoring, backups or capacity testing.
- No automatic Supabase database backups on the Free plan.
- No confidentiality guarantee for content sent through Gemini Free tier; Google's current pricing/terms say Free-tier content may be used to improve products.
- No compliance approval for student personal information or confidential institutional documents.

This setup is useful for an educational pilot and portfolio demonstration. For a university-wide service with private student data, predictable performance, backups, and availability commitments, a $0-only design is not a responsible production guarantee.
