create table if not exists public.aegis_documents (
    document_id text primary key,
    owner_id uuid not null references auth.users(id) on delete cascade,
    filename text not null,
    content_sha256 char(64) not null,
    chunk_count integer not null check (chunk_count >= 0),
    pages_read integer null check (pages_read is null or pages_read >= 0),
    uploaded_at timestamptz not null default now(),
    unique (owner_id, content_sha256)
);
create index if not exists aegis_documents_owner_uploaded_idx
    on public.aegis_documents (owner_id, uploaded_at desc);

create table if not exists public.aegis_conversations (
    id uuid primary key,
    owner_id uuid not null references auth.users(id) on delete cascade,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);
create index if not exists aegis_conversations_owner_updated_idx
    on public.aegis_conversations (owner_id, updated_at desc);

alter table public.aegis_documents enable row level security;
alter table public.aegis_conversations enable row level security;

revoke all on table public.aegis_documents from anon, authenticated;
revoke all on table public.aegis_conversations from anon, authenticated;
grant select, insert, update, delete on table public.aegis_documents to authenticated;
grant select, insert, update, delete on table public.aegis_conversations to authenticated;

drop policy if exists "Users manage their own AegisRAG documents" on public.aegis_documents;
create policy "Users manage their own AegisRAG documents"
    on public.aegis_documents for all to authenticated
    using ((select auth.uid()) = owner_id)
    with check ((select auth.uid()) = owner_id);

drop policy if exists "Users manage their own AegisRAG conversations" on public.aegis_conversations;
create policy "Users manage their own AegisRAG conversations"
    on public.aegis_conversations for all to authenticated
    using ((select auth.uid()) = owner_id)
    with check ((select auth.uid()) = owner_id);
