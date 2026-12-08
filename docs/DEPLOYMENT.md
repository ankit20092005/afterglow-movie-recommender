# Deploy Afterglow on Render's free tier

This guide was checked against provider documentation on **8 December 2026**.
Render supports free web services. Hugging Face currently requires a paid plan
to create Docker Spaces even though CPU Basic has no hourly charge, so Render
is the free route documented here. See [Render free services](https://render.com/docs/free)
and [Hugging Face's creation requirements](https://huggingface.co/docs/hub/spaces-overview).

## 1. Prepare the repository

1. Run `python -m pytest -q` in your virtual environment.
2. Run `docker compose up --build -d` and complete onboarding at
   `http://localhost:8501`; rate a film and verify refreshed recommendations.
3. Push the source repository to GitHub. Include `Dockerfile`, `render.yaml`,
   `requirements*.txt`, `src/`, `api/`, `app/`, `.streamlit/`, `scripts/`, and
   `reports/evaluation/selected_config.json`. Keep the reports and screenshots
   for your portfolio. Do not force-add ignored data, models, `.env`, or sessions.
4. Check the GitHub **Actions** tab after the push. The workflow runs tests only;
   it does not publish services or require cloud credentials.

The Docker build downloads public MovieLens, merges the packaged Hindi/Bengali
catalog, and fits the serving artifact. No
TMDB key, model upload, notebook execution, or training at server startup is
required. `demo_manifest.json` records the backend, split counts and hashes;
`runtime_versions.txt` records installed dependencies. If Surprise cannot be
installed, auto mode uses sparse SVD. The README benchmark remains explicitly
Surprise-based. Rebuild/evaluate a changed dataset or backend before claiming
identical metrics.

## 2. Create the API service

In Render, select **New → Web Service**, connect your GitHub repository, and set:

| Setting | Value |
| --- | --- |
| Name | Your unique API name, for example `yourname-afterglow-api` |
| Language/runtime | Docker |
| Dockerfile path | `./Dockerfile` |
| Docker build context | `.` |
| Instance type | **Free** |
| Health check path | `/health` |
| Docker command | Leave blank; the image starts `scripts/serve.py` |

Add `SERVICE_ROLE=api` in **Environment**, then deploy. The startup script binds
to `0.0.0.0:$PORT`; Render supplies `PORT`. After deployment, copy the **actual**
HTTPS API URL from Render and set `API_PUBLIC_URL` to that value, without a trailing
slash. Redeploy after changing environment values. This makes SVG poster URLs
usable by a browser instead of exposing internal container addresses.

Open `https://YOUR-API.onrender.com/health` and confirm HTTP 200 with
`{"status":"ok","data_ready":true}`. Open `/docs` to inspect API routes.
These fields and the port contract follow [Render's web-service guide](https://render.com/docs/web-services).

## 3. Create the Streamlit service

Create a second **Docker Web Service** from the same repository and branch.
Select **Free**, keep the Docker command blank, and set:

| Setting or environment variable | Value |
| --- | --- |
| Health check path | `/_stcore/health` |
| `SERVICE_ROLE` | `app` |
| `MOVIE_API_URL` | The actual API HTTPS URL from step 2 |

Deploy, then open the new Streamlit URL. On the API service, set
`API_CORS_ORIGINS` to this exact HTTPS app origin and redeploy. Streamlit's own
backend makes API calls; CORS still restricts browser-origin API use. CORS is
not authentication. Preserve Streamlit's built-in XSRF protection.

If the API was sleeping, open its `/health` page first, wait until ready, then
retry the app. The client uses bounded request timeouts and friendly messages.

## 4. Verify and share

1. Choose three movies and a genre, then open your recommendations.
2. Check that poster URLs use HTTPS, explanations identify liked movies, and
   a five-star rating removes that movie and refreshes the recommendations.
3. Open a private browser window and confirm it starts with a separate profile.
4. Check both services' health pages and Render logs.
5. Put the Streamlit URL in the README's live-demo placeholder and record a
   short onboarding/rating GIF for `docs/assets/demo.gif`.

## Optional: use the Blueprint

[`render.yaml`](../render.yaml) declares the same two free services and passes
the API's `RENDER_EXTERNAL_URL` to Streamlit and the public-poster setting.
Create **New → Blueprint**, select the repository, and review both free plans.
When prompted for `API_CORS_ORIGINS`, use your intended app origin, then update
it to the actual URL if Render assigns a different name. Replace both service
names and their `fromService` references together if using custom names.
The file contains no API keys. Field definitions are in
[Render's Blueprint reference](https://render.com/docs/blueprint-spec).

## Environment variables and secrets

| Variable | Where | Purpose |
| --- | --- | --- |
| `SERVICE_ROLE` | Each service | `api` or `app` |
| `PORT` | Injected by Render | Listening port; no hardcoded public port |
| `MOVIE_API_URL` | App | Server-to-server HTTPS API address |
| `API_PUBLIC_URL` | API | Browser-reachable HTTPS address for posters |
| `API_CORS_ORIGINS` | API | Comma-separated permitted browser origins |
| `TMDB_API_KEY` / `TMDB_ACCESS_TOKEN` | Local enrichment environment only | Optional metadata credentials |

Keep local credentials in ignored `.env`; `.dockerignore` also excludes them
and local databases. Do not use Docker build arguments for credentials. The
default image intentionally performs no TMDB enrichment: adding a runtime key
will not change its baked catalog. To publish enriched metadata later, run a
separate trusted enrichment job, rebuild the model, and package the reviewed
artifacts with matching dependencies and TMDB attribution. If that job runs
on Render, add its key through the dashboard's environment/secret controls;
never put it in Git, a Dockerfile, logs, screenshots, or frontend code.

## Free-tier limits and session behavior

Render's free web services sleep after **15 minutes** without traffic and can
take roughly a minute to wake. The workspace shares **750 instance-hours per
month**, so two continuously running services would exceed that allowance.
Both services have **512 MB RAM** on the documented free plan. This setup is
for occasional demos; monitor memory and included build/bandwidth usage.
[Free-tier details](https://render.com/docs/free),
[service sizes](https://render.com/docs/blueprint-spec).

Free services cannot attach a persistent disk. SQLite feedback is temporary on
Render and disappears when the API restarts, redeploys or sleeps. If a browser
still holds a lost session, reload the page and choose favorites again. Local
Docker uses a named volume and preserves feedback. Durable public accounts would
require a separate database; none is provisioned by this project.

The app is a public anonymous demo, and API user IDs refer to MovieLens example
profiles. Do not collect private viewing histories through this deployment.
