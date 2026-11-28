#!/bin/sh
# Runs once, when the postgres container initialises an empty data directory.
set -eu

psql --username "${POSTGRES_USER:-postgres}" --dbname postgres \
    --set owner_password="$CA_OWNER_PASSWORD" \
    --set app_password="$CA_APP_PASSWORD" \
    --set database="$POSTGRES_DB" \
    --file /etc/contract-analyzer/roles.sql
