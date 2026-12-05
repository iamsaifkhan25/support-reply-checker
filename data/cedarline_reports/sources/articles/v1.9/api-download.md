# Create a report export using the API

Cedarline Reports · v1.9 · Effective 2026-09-14

## Create an export job

Call POST /v1/export-jobs to create a report export job. The response includes a job ID.

## Check whether the job has finished

Use GET /jobs/{job_id} to check export progress. Wait until the status is ready before retrieving the download link.
