# Troubleshoot report API errors

Cedarline Reports · v1.8 · Effective 2026-07-06

## Request throttled

A throttled export request returns HTTP 429 with the code RATE_LIMIT.

## Expired download link

HTTP 410 with EXPORT_LINK_EXPIRED means the file link has expired. Generate a new link from the export record.
