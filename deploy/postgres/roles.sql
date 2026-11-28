-- Run once per database by a superuser:
--   psql -v owner_password=... -v app_password=... -v database=contract_analyzer -f roles.sql
-- ca_owner owns the schema and runs migrations (BYPASSRLS, for the webhook dispatcher function).
-- ca_app is what the API and worker use: data access only, always under row-level security.
\set ON_ERROR_STOP on

SELECT format('CREATE ROLE ca_owner LOGIN BYPASSRLS PASSWORD %L', :'owner_password')
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'ca_owner') \gexec

SELECT format('CREATE ROLE ca_app LOGIN PASSWORD %L', :'app_password')
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'ca_app') \gexec

SELECT format('ALTER DATABASE %I OWNER TO ca_owner', :'database') \gexec

\connect :database

ALTER SCHEMA public OWNER TO ca_owner;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO ca_app;

ALTER DEFAULT PRIVILEGES FOR ROLE ca_owner IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO ca_app;
ALTER DEFAULT PRIVILEGES FOR ROLE ca_owner IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO ca_app;
ALTER DEFAULT PRIVILEGES FOR ROLE ca_owner IN SCHEMA public
    GRANT EXECUTE ON FUNCTIONS TO ca_app;
