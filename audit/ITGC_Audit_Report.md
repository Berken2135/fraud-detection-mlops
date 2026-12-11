# IT General Controls (ITGC) Audit — Fraud Detection MLOps

**System:** Real-Time Credit Card Fraud Detection API
**Environment:** Azure Container Apps (public HTTPS endpoint) + Azure Database for PostgreSQL
**Repository:** github.com/Berken2135/fraud-detection-mlops (public)
**Audit date:** 2026-12-11
**Prepared by:** Berken Taylan Gedik (self-review)

> This is a portfolio exercise, not a formal audit opinion. It reviews the
> project's own code and configuration to practise ITGC concepts. Findings are
> written from what the repository actually contains.

## 1. Scope

Four ITGC areas were reviewed for the deployed fraud-detection service and its
codebase:

1. **Access management** — who can reach the API and `/admin`, how secrets and
   keys are handled, and who can change the repository.
2. **Change management** — how code moves to production: pull requests, review,
   CI/CD and branch protection.
3. **IT operations** — monitoring, logging, health checks, backups and model
   versioning.
4. **Security** — HTTPS, secrets in code, dependency risk and input validation.

Out of scope: the underlying Azure platform controls, the correctness of the ML
model, and anything requiring access beyond this repository and its GitHub
settings.

## 2. Method

Evidence was gathered directly from the repository and its GitHub configuration:
reading the application code (`api/`, `src/`), the `Dockerfile`s, the deploy
script (`deploy/azure/deploy.sh`), the GitHub Actions workflows
(`.github/workflows/`), the dependency files and the README; inspecting pull
requests, reviews, collaborators and branch protection through the GitHub API;
and scanning tracked files for hardcoded secrets. Each control was rated
**Effective**, **Partly effective** or **Not effective**. The full evidence
table is in [`Control_Matrix.csv`](Control_Matrix.csv).

## 3. Summary of results

| Area | Controls tested | Effective | Partly | Not effective |
|---|---|---|---|---|
| Access management | 4 | 2 | 1 | 1 |
| Change management | 3 | 1 | 1 | 1 |
| IT operations | 3 | 1 | 2 | 0 |
| Security | 3 | 2 | 1 | 0 |
| **Total** | **13** | **6** | **5** | **2** |

**Overall:** The project shows good control awareness for a portfolio: the admin
endpoint is authenticated and disabled by default in the cloud, secrets are kept
out of source code, traffic is encrypted, inputs are validated, and models are
versioned and traceable. The main weaknesses are expected for a solo,
demonstration project: the prediction API is public with no authentication,
changes are not independently reviewed and not gated by branch protection, and
dependencies are neither pinned nor scanned.

## 4. Findings

Findings are raised for the controls rated Partly or Not effective. Risk is
rated in the context of a portfolio project that serves a public dataset and
stores no real personal data.

### Finding 1 — Prediction API is publicly reachable with no authentication
- **Risk:** Medium
- **Evidence:** `/predict`, `/predict/batch`, `/health` and `/docs` have no auth
  and run on an external ingress (`api/main.py:96-156`;
  `deploy/azure/deploy.sh:165`). The repository is public.
- **Recommendation:** Require an API key (reuse the existing `X-API-Key` pattern
  from `/admin`) on the prediction endpoints, or place the app behind a gateway.
  At minimum, document that the endpoint is intentionally open for demo purposes.

### Finding 2 — No branch protection on `main`; CI is not a required check
- **Risk:** Medium
- **Evidence:** CI (`ruff` + `pytest` + docker build) runs on every push and PR
  (`.github/workflows/ci.yml`), but `main` has no branch protection (GitHub API:
  "Branch not protected"), so a failing or unreviewed change can still be merged
  or pushed directly.
- **Recommendation:** Enable branch protection on `main` requiring the CI status
  check to pass and disallowing direct pushes.

### Finding 3 — Changes are not independently reviewed (segregation of duties)
- **Risk:** Medium
- **Evidence:** All 7 pull requests (#1–#7) were authored and merged by the same
  person with no reviews recorded.
- **Recommendation:** Inherent to a one-person project. Note the limitation, and
  if a second contributor joins, require one approving review before merge. A
  self-review checklist on each PR is a lightweight interim step.

### Finding 4 — No alerting or monitoring dashboard
- **Risk:** Low
- **Evidence:** A `/health` endpoint and per-prediction database logging exist
  (`api/main.py:86-93`; `api/db.py`), and Container Apps streams logs to Log
  Analytics, but app logging is only `print()` and there is no dashboard or
  alert (noted under Future improvements in the README).
- **Recommendation:** Add a basic alert (e.g. on `/health` returning `degraded`
  or on container restarts) and, as planned, a dashboard over the predictions
  table.

### Finding 5 — Database backups not configured or documented
- **Risk:** Low
- **Evidence:** The database is Azure PostgreSQL Flexible Server
  (`deploy/azure/deploy.sh:95-99`), which has default automated backups, but no
  retention setting or restore procedure is configured or documented in the repo.
- **Recommendation:** Confirm and document the backup retention, and note a
  simple restore step, so recovery is a deliberate control rather than a platform
  default.

### Finding 6 — Dependencies are not pinned and not scanned
- **Risk:** Medium
- **Evidence:** `requirements.txt` and `requirements-api.txt` use version ranges
  with no lock file; there is no Dependabot config and CI runs no dependency or
  image vulnerability scan.
- **Recommendation:** Pin exact versions (or add a lock file) for reproducible
  builds, and enable Dependabot alerts and/or a `pip-audit` step in CI.

## 5. Conclusion

The project demonstrates a solid, deliberate grasp of IT general controls for
its size: 6 of 13 controls are fully effective and only 2 are not effective,
with no High-risk findings. The effective controls (admin authentication,
secrets management, HTTPS, input validation, model versioning) are the ones that
matter most. The gaps — an open prediction endpoint, no branch protection or
independent review, and unpinned/unscanned dependencies — are typical of a solo
demonstration project and are all straightforward to remediate. No real
production or personal data is at risk, which keeps every finding at Medium or
Low. Addressing Findings 1, 2 and 6 would meaningfully raise the control
maturity of the project.
