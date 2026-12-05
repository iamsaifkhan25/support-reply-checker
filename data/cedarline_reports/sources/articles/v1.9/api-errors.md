# Troubleshoot report API errors

Cedarline Reports · v1.9 · Effective 2026-09-14

## Request throttled

A throttled export request returns HTTP 429 with the code EXPORT_RATE_LIMIT. Use the new code in client-side error handling.

## Expired download link

HTTP 410 with EXPORT_LINK_EXPIRED means the file link has expired. Generate a new link from the export record.
