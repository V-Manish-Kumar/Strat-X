# STRAT-X Authorization & Access Control (Phase 9)

Authorization is decoupled from authentication (`stratx.auth.service`, `stratx.api.dependencies`) using role-based access control (**RBAC**) plus strict **object-level ownership enforcement** to prevent Broken Object Level Authorization (**BOLA / IDOR**).

## Roles & Permission Matrix

Canonical roles seeded idempotently in the `roles` table (`ROLE_PERMISSIONS`):

| Role | Assigned Scope | Permissions Granted |
| --- | --- | --- |
| `viewer` | Read-only consumers & local `demo_viewer` | `system:read`, `discovery:read`, `analytics:read`, `ml:read`, `knowledge:read`, `evidence:read`, `dashboard:read`, `agents:read` |
| `analyst` | Default self-registered role (`POST /auth/register`) | All `viewer` permissions + `ml:predict`, `scouting:run`, `workflows:create`, `workflows:cancel`, `conversations:manage`, `reports:create`, `reports:export` |
| `coach` | Coaching staff | All `analyst` permissions + `workflows:review` (approve/reject `WAITING_FOR_REVIEW` workflows) |
| `admin` | Provisioned operators (`stratx api provision-user`) | All `coach` permissions + `admin:users`, `admin:config`, `jobs:admin` |

- Self-registration (`POST /api/v1/auth/register`) accepts zero client role fields and unconditionally assigns `("analyst",)`.
- Elevated `coach` and `admin` accounts can only be provisioned by an existing administrator via `POST /api/v1/auth/admin/users` or the operator CLI (`stratx api provision-user`).

## Object-Level Access Control (BOLA Protection)

Owned resources store an immutable `owner_user_id` column (`background_jobs`, `workflow_runs`, `conversations`, `reports`):

- Every `GET`, `PATCH`, `DELETE`, `POST /cancel`, `POST /resume`, `POST /review`, `/events`, `/trace`, `/messages`, `/evidence`, and `/export` handler verifies `resource.owner_user_id == principal.user_id` inside `PersistentPlatformService` (`_ensure_owner()`), unless `"admin"` is in `principal.roles`.
- `DELETE /conversations` always filters by the authenticated user's ID, including for administrators. It accepts no target account, requires `conversations:manage` and does not depend on an AI provider key.
- Mismatched ownership raises `PermissionError` mapped cleanly to **HTTP `403`** (`AUTHORIZATION_DENIED`) with zero resource metadata leaked.
- Automated cross-user tests verify that `viewer` cannot call `/workflows` (`403`) or `/ml/predict` (`403`), and that one authenticated `analyst`/`coach` cannot access, review, cancel, message, or delete another user's workflows, jobs, conversations, or reports (`403`).
