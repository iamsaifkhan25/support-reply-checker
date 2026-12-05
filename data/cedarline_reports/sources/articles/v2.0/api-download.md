# Create a report export using the API

Cedarline Reports · v2.0 · Effective 2026-11-09

## Create an export job

Call POST /v2/export-jobs to create a report export job. The POST /v1/export-jobs route was retired in v2.0.

## Check whether the job has finished

Use GET /jobs/{job_id} to check export progress. Wait until the status is ready before retrieving the download link.
