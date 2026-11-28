"""Verify GitHub's owner review and reserve MLkit's single protected reading."""

import argparse
import http.client
import json
import os
import re
import sys
from collections.abc import Callable, Mapping

from mlkit.errors import EXIT_BUDGET, EXIT_DATA, EXIT_HELD_OUT, KitError

REPOSITORY = "chadlis/mlkit"
OWNER = "chadlis"
OWNER_ID = 10175112
WORKFLOW = f"{REPOSITORY}/.github/workflows/evaluator.yml@refs/heads/main"
API_REPOSITORY = f"/repos/{REPOSITORY}"
ENVIRONMENT = "held-out"
ENVIRONMENT_ROUTE = f"{API_REPOSITORY}/environments/{ENVIRONMENT}"
SPENT_REF = "refs/tags/mlkit-held-out-reading-spent"
SPENT_ROUTE = f"{API_REPOSITORY}/git/ref/{SPENT_REF.removeprefix('refs/')}"
COMMIT = re.compile(r"[0-9a-f]{40}")
Api = Callable[..., tuple[int, object]]


def _refused(code: str, message: str) -> KitError:
    return KitError(code, EXIT_HELD_OUT, message)


def _context(values: Mapping[str, str]) -> tuple[str, str]:
    required = {
        "GITHUB_ACTIONS": "true",
        "GITHUB_ACTOR": OWNER,
        "GITHUB_ACTOR_ID": str(OWNER_ID),
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REPOSITORY": REPOSITORY,
        "GITHUB_REPOSITORY_OWNER_ID": str(OWNER_ID),
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_WORKFLOW_REF": WORKFLOW,
    }
    run_id = values.get("GITHUB_RUN_ID", "")
    sha = values.get("GITHUB_SHA", "")
    if (
        any(values.get(key) != value for key, value in required.items())
        or not re.fullmatch(r"[1-9][0-9]*", run_id)
        or not COMMIT.fullmatch(sha)
        or values.get("GITHUB_WORKFLOW_SHA") != sha
    ):
        raise _refused("EVALUATOR_CONTEXT_REFUSED", "the evaluator requires an owner dispatch on main, on its first attempt")
    return run_id, sha


def _get(api: Api, route: str):
    status, data = api("GET", route)
    if status != 200:
        raise _refused("EVALUATOR_PROTECTION_UNAVAILABLE", "GitHub could not verify evaluator protection")
    return data


def _is_owner(user) -> bool:
    return user["login"] == OWNER and type(user["id"]) is int and user["id"] == OWNER_ID


def _environment(api: Api) -> int:
    environment = _get(api, ENVIRONMENT_ROUTE)
    try:
        identity = environment["id"]
        policy = environment["deployment_branch_policy"]
        rule, = [rule for rule in environment["protection_rules"] if rule["type"] == "required_reviewers"]
        reviewer, = rule["reviewers"]
        if (
            environment["name"] != ENVIRONMENT or type(identity) is not int or identity <= 0
            or policy["custom_branch_policies"] is not True or policy["protected_branches"] is not False
            or rule["prevent_self_review"] is not False or reviewer["type"] != "User"
            or not _is_owner(reviewer["reviewer"])
        ):
            raise ValueError
        policies = _get(api, ENVIRONMENT_ROUTE + "/deployment-branch-policies")
        branch, = policies["branch_policies"]
        if policies["total_count"] != 1 or branch["name"] != "main" or branch["type"] != "branch":
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise _refused("EVALUATOR_PROTECTION_INVALID", "held-out must require the owner and allow only the main branch") from None
    return identity


def _owner_approval(api: Api, run_id: str, environment: int) -> None:
    approvals = _get(api, f"{API_REPOSITORY}/actions/runs/{run_id}/approvals")
    try:
        states = [
            review["state"] for review in approvals
            if _is_owner(review["user"])
            and any(entry["name"] == ENVIRONMENT and entry["id"] == environment for entry in review["environments"])
        ]
        if states != ["approved"]:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise _refused("EVALUATOR_APPROVAL_REQUIRED", "the owner must approve this run in the protected environment") from None


def _tag_unavailable() -> KitError:
    return KitError("EVALUATION_LEDGER_UNAVAILABLE", EXIT_DATA, "GitHub could not verify the project reservation")


def _require_unspent(api: Api) -> None:
    status, data = api("GET", SPENT_ROUTE)
    if status == 200 and isinstance(data, dict) and data.get("ref") == SPENT_REF:
        raise KitError("EVALUATION_READING_SPENT", EXIT_BUDGET, "the project reading has already been reserved")
    if status != 404:
        raise _tag_unavailable()


def admit(values: Mapping[str, str], api: Api, *, reserve: bool = False) -> None:
    """Check the environment before referencing it, then require review and create the fixed ref."""
    run_id, sha = _context(values)
    identity = _environment(api)
    _require_unspent(api)
    if not reserve:
        return

    _owner_approval(api, run_id, identity)
    status, data = api("POST", f"{API_REPOSITORY}/git/refs", {"ref": SPENT_REF, "sha": sha})
    if status == 201 and isinstance(data, dict) and data.get("ref") == SPENT_REF:
        target = data.get("object")
        if isinstance(target, dict) and target.get("type") == "commit" and target.get("sha") == sha:
            return
    # A conflicting create can race with another verified dispatch. An HTTP status alone is not proof.
    if status in (409, 422):
        _require_unspent(api)
    raise _tag_unavailable()


def _github(method: str, route: str, body: dict | None = None) -> tuple[int, object]:
    token = os.environ.get("GH_TOKEN")
    if not token:
        raise _refused("EVALUATOR_API_UNAVAILABLE", "the evaluator requires the GitHub job token")
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": "mlkit-evaluator",
        "X-GitHub-Api-Version": "2026-03-10",
    }
    connection = http.client.HTTPSConnection("api.github.com", timeout=10)
    try:
        connection.request(method, route, body=json.dumps(body) if body is not None else None, headers=headers)
        with connection.getresponse() as response:
            if response.status not in (200, 201):
                return response.status, None
            return response.status, json.loads(response.read(1_000_000))
    except (OSError, http.client.HTTPException, ValueError):
        raise _refused("EVALUATOR_API_UNAVAILABLE", "GitHub could not verify evaluator admission") from None
    finally:
        connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check", "reserve"))
    args = parser.parse_args()
    try:
        admit(os.environ, _github, reserve=args.phase == "reserve")
    except KitError as error:
        print(f"{error.code}: {error.message}", file=sys.stderr)
        return error.exit
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
