-- Supabase default privileges may grant all table operations to service_role.
-- Source identities must be published only by the guarded completion RPC.
-- Forward correction: retain migration029 and its recorded checksum unchanged.
REVOKE ALL ON TABLE public.document_title_identities FROM service_role;
GRANT SELECT ON TABLE public.document_title_identities TO service_role;
