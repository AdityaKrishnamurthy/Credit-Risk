# Plan 001 Notes — Project Setup, Ingestion, and Schema Relationships

## Core Concepts Explained Simply

### 1. Reproducible project layout
Separating raw data (`data/raw/`), database/processed outputs (`data/processed/`, `*.duckdb`), SQL queries (`sql/`), tested reusable Python code (`src/`), exploration notebooks (`notebooks/`), serving code (`api/`, `dashboard/`), and tests (`tests/`) means any teammate or reviewer can clone the repository and run the exact same pipeline commands (`make data`, `make features`, `make train`, `make evaluate`, or `uv run python tasks.py <target>`) without hunting through ad-hoc scripts.

### 2. `uv` environments and lockfiles
`pyproject.toml` declares the exact Python version (`3.12`) and dependencies, while `uv.lock` pins exact resolved package versions and hashes. Running `uv sync --locked` recreates the exact environment on Windows locally and on Ubuntu in GitHub Actions, preventing "worked on my machine" dependency drift.

### 3. Why raw data is never committed
The Home Credit CSVs are hundreds of megabytes of static third-party competition files. Committing them bloats Git history permanently, slows every clone, and risks violating dataset distribution terms. Instead, `.gitignore` excludes `data/raw/`, `data/processed/`, and `*.duckdb`, and `src/data/download.py` documents and automates fetching them with user credentials.

### 4. DuckDB as an in-process analytical database
DuckDB runs inside the Python process with no external database server to install or administer. Because it reads CSVs and stores data in a compressed columnar format, multi-million-row joins, aggregations, and window functions across the 7 Home Credit tables run in seconds on a laptop while keeping SQL version-controlled in `.sql` files.

### 5. CI for data projects without real data
Continuous integration should verify code formatting, imports, and pipeline logic on every push without requiring private Kaggle tokens or gigabytes of competition data. Unit tests build tiny synthetic CSV fixtures in temporary directories to test credential checks, DuckDB ingestion, and edge cases like non-UTF-8 characters and idempotent reloads.

---

## Home Credit Tables and Key Relationships

The dataset models a loan application (`application_train` / `application_test`) enriched by external credit bureau history and internal Home Credit repayment history:

| Table | Grain (1 row per) | Primary / Foreign Keys | Contents |
|---|---|---|---|
| `application_train` | Current loan application (labeled) | `SK_ID_CURR` (PK) | Applicant demographics, income, loan amount, external scores, and `TARGET` (`0` repaid, `1` default) |
| `application_test` | Current loan application (unlabeled) | `SK_ID_CURR` (PK) | Same features as `application_train` without `TARGET` |
| `bureau` | Prior loan at another financial institution | `SK_ID_BUREAU` (PK), `SK_ID_CURR` (FK) | Credit bureau records: active/closed status, credit sum, debt, overdue days |
| `bureau_balance` | Monthly snapshot of a bureau loan | (`SK_ID_BUREAU`, `MONTHS_BALANCE`), `SK_ID_BUREAU` (FK) | Monthly status codes (`C`, `0`, `1`..`5`, `X`) for each `SK_ID_BUREAU` |
| `previous_application` | Prior application at Home Credit | `SK_ID_PREV` (PK), `SK_ID_CURR` (FK) | Historical Home Credit loans: requested vs granted amount, approval/refusal status |
| `pos_cash_balance` | Monthly snapshot of prior POS/cash loan | (`SK_ID_PREV`, `MONTHS_BALANCE`), `SK_ID_PREV` (FK), `SK_ID_CURR` (FK) | Remaining instalments and days past due (`SK_DPD`) per month |
| `installments_payments` | Single scheduled/actual payment on prior loan | `SK_ID_PREV` (FK), `SK_ID_CURR` (FK) | Scheduled due date/amount vs actual payment date/amount |
| `credit_card_balance` | Monthly snapshot of prior credit card | (`SK_ID_PREV`, `MONTHS_BALANCE`), `SK_ID_PREV` (FK), `SK_ID_CURR` (FK) | Monthly balance, credit limit, drawings, payments, and DPD |

### Relationship Diagram

```text
application_train / application_test
  PK: SK_ID_CURR
   |
   +--- (1 : N on SK_ID_CURR) ---> bureau
   |                                 PK: SK_ID_BUREAU
   |                                  |
   |                                  +--- (1 : N on SK_ID_BUREAU) ---> bureau_balance
   |
   +--- (1 : N on SK_ID_CURR) ---> previous_application
                                     PK: SK_ID_PREV
                                      |
                                      +--- (1 : N on SK_ID_PREV, SK_ID_CURR) ---> pos_cash_balance
                                      +--- (1 : N on SK_ID_PREV, SK_ID_CURR) ---> installments_payments
                                      +--- (1 : N on SK_ID_PREV, SK_ID_CURR) ---> credit_card_balance
```

> [!IMPORTANT]
> Joining `application_train` directly to `bureau` and `previous_application` at the same time causes a Cartesian row explosion (`N_bureau * N_prev` rows per applicant). Every child table must first be aggregated up to the `SK_ID_CURR` grain (and `bureau_balance` must first be aggregated to `SK_ID_BUREAU`, then to `SK_ID_CURR`) before joining back to applications.

---

## 5 Likely Interview Questions & Short Answers

1. **Why use DuckDB instead of loading all 7 CSVs into pandas?**
   DuckDB uses columnar, vectorized execution and spills to disk cleanly if needed, so multi-million-row joins and SQL window functions run much faster and with far less RAM than pandas `merge`/`groupby`, while letting us keep feature logic in clean `.sql` files.

2. **How do the keys connect `bureau_balance` to `application_train`?**
   `bureau_balance` has `SK_ID_BUREAU`, not `SK_ID_CURR`. You must join or aggregate `bureau_balance` by `SK_ID_BUREAU` first, attach `SK_ID_CURR` via `bureau`, and then aggregate to `SK_ID_CURR` before joining to `application_train`.

3. **Why shouldn't raw datasets be tracked in Git, and how do you still test ingestion in CI?**
   Raw CSVs bloat the repo and require Kaggle authentication. Instead, we ignore `data/raw/` and `*.duckdb` in `.gitignore`, provide an automated download script with clear credential errors, and run CI unit tests against tiny synthetic CSV fixtures in temporary directories.

4. **Why pin `pyproject.toml` and commit `uv.lock`?**
   `pyproject.toml` states version constraints, while `uv.lock` freezes exact transitive dependency versions and hashes so local runs and CI install identical libraries.

5. **What happens if you re-run the DuckDB loader twice?**
   Using `CREATE OR REPLACE TABLE ...` makes loading idempotent—re-running overwrites existing tables cleanly instead of appending duplicate rows or crashing on pre-existing tables.
