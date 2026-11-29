"""Exercise evaluator admission with synthetic GitHub metadata and no protected input."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock

import pytest
import yaml

from mlkit import evaluator_admission
from mlkit.errors import KitError

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "evaluator.yml"
REPO = "/repos/chadlis/mlkit"
ENVIRONMENT = REPO + "/environments/held-out"
BRANCHES = ENVIRONMENT + "/deployment-branch-policies"
APPROVALS = REPO + "/actions/runs/12/approvals"
CREATE = REPO + "/git/refs"
SPENT = "refs/tags/mlkit-held-out-reading-spent"
READ = REPO + "/git/ref/tags/mlkit-held-out-reading-spent"
OWNER_ID = 10175112
SHA = "a" * 40
CONTEXT = {
    "GITHUB_ACTIONS": "true",
    "GITHUB_ACTOR": "chadlis",
    "GITHUB_ACTOR_ID": str(OWNER_ID),
    "GITHUB_EVENT_NAME": "workflow_dispatch",
    "GITHUB_REF": "refs/heads/main",
    "GITHUB_REPOSITORY": "chadlis/mlkit",
    "GITHUB_REPOSITORY_OWNER_ID": str(OWNER_ID),
    "GITHUB_RUN_ATTEMPT": "1",
    "GITHUB_RUN_ID": "12",
    "GITHUB_SHA": SHA,
    "GITHUB_WORKFLOW_REF": "chadlis/mlkit/.github/workflows/evaluator.yml@refs/heads/main",
    "GITHUB_WORKFLOW_SHA": SHA,
}


class GitHub:
    def __init__(self):
        self.environment = {
            "id": 23,
            "name": "held-out",
            "protection_rules": [{
                "type": "required_reviewers",
                "prevent_self_review": False,
                "reviewers": [{"type": "User", "reviewer": {"login": "chadlis", "id": OWNER_ID}}],
            }],
            "deployment_branch_policy": {"custom_branch_policies": True, "protected_branches": False},
        }
        self.branches = {"total_count": 1, "branch_policies": [{"name": "main", "type": "branch"}]}
        self.approvals = [{
            "state": "approved",
            "user": {"login": "chadlis", "id": OWNER_ID},
            "environments": [{"name": "held-out", "id": 23}],
        }]
        self.responses = {}
        self.requests = []
        self.tag = None
        self.race = None
        self.lock = Lock()

    def __call__(self, method, route, body=None):
        with self.lock:
            self.requests.append((method, route, body))
        if (method, route) in self.responses:
            return self.responses[method, route]
        if method == "GET":
            if route == READ:
                with self.lock:
                    return (200, self.tag) if self.tag else (404, {})
            if route == BRANCHES:
                return 200, self.branches
            if route == APPROVALS:
                return 200, self.approvals
            assert route == ENVIRONMENT
            return 200, self.environment
        assert method == "POST" and route == CREATE
        if self.race is not None:
            self.race.wait(timeout=5)
        with self.lock:
            if self.tag is not None:
                return 422, {"message": "already exists"}
            self.tag = {"ref": body["ref"], "object": {"type": "commit", "sha": body["sha"]}}
            return 201, self.tag


def check(github, *, context=None, reserve=False):
    evaluator_admission.admit(CONTEXT if context is None else context, github, reserve=reserve)


def test_workflow_orders_the_owner_gate_reservation_and_aggregate_publication():
    source = WORKFLOW.read_text()
    workflow = yaml.safe_load(source)
    assert set(workflow.get("on", workflow.get(True))) == {"workflow_dispatch"}
    assert "secrets." not in source
    assert workflow["permissions"] == {}
    assert workflow["concurrency"]["cancel-in-progress"] is False
    gate = workflow["jobs"]["check-environment"]
    assert "environment" not in gate
    assert gate["permissions"]["contents"] == "read"
    for check_in_condition in (
        "github.repository == 'chadlis/mlkit'",
        "github.ref == 'refs/heads/main'",
        "github.run_attempt == '1'",
        "github.actor_id == github.repository_owner_id",
        "github.triggering_actor == github.repository_owner",
    ):
        assert check_in_condition in gate["if"]
    reading = workflow["jobs"]["held-out-reading"]
    assert reading["needs"] == "check-environment"
    assert reading["environment"] == "held-out"
    assert not any("runner." in value for value in reading["env"].values())
    positions = {step.get("id"): pos for pos, step in enumerate(reading["steps"])}
    assert positions["worker"] < positions["verify"] < positions["reserve"] < positions["evaluate"] < positions["publish"]
    assert reading["steps"][positions["reserve"]]["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert "GH_TOKEN" not in reading["steps"][positions["evaluate"]].get("env", {})
    assert reading["steps"][positions["publish"]]["with"]["path"].splitlines() == [
        "${{ runner.temp }}/mlkit-published/aggregate.json",
        "${{ runner.temp }}/mlkit-published/aggregate.md",
        "${{ runner.temp }}/mlkit-published/review.json",
    ]


@pytest.mark.parametrize(("field", "value"), [
    ("GITHUB_ACTIONS", "false"),
    ("GITHUB_ACTOR", "someone-else"),
    ("GITHUB_ACTOR_ID", "123"),
    ("GITHUB_EVENT_NAME", "push"),
    ("GITHUB_REF", "refs/tags/main"),
    ("GITHUB_REPOSITORY", "someone/mlkit"),
    ("GITHUB_RUN_ATTEMPT", "2"),
    ("GITHUB_RUN_ID", "../../../"),
    ("GITHUB_WORKFLOW_REF", "chadlis/mlkit/.github/workflows/anything.yml@refs/heads/main"),
    ("GITHUB_WORKFLOW_SHA", "b" * 40),
])
def test_other_workflows_users_branches_and_attempts_are_refused_before_api_use(field, value):
    github = GitHub()
    with pytest.raises(KitError) as error:
        check(github, context=dict(CONTEXT, **{field: value}), reserve=True)
    assert error.value.exit == 9
    assert github.requests == []


@pytest.mark.parametrize("setting", ["missing", "empty", "wrong-reviewer", "second-reviewer", "prevent-self", "open"])
def test_missing_or_unsafe_environment_preflight_never_spends_the_reading(setting):
    github = GitHub()
    rule = github.environment["protection_rules"][0]
    if setting == "missing":
        github.responses["GET", ENVIRONMENT] = (404, {})
    elif setting == "empty":
        github.environment["protection_rules"].clear()
    elif setting == "wrong-reviewer":
        rule["reviewers"][0]["reviewer"]["id"] = 321
    elif setting == "second-reviewer":
        rule["reviewers"].append({"type": "Team", "reviewer": {"id": 1}})
    elif setting == "prevent-self":
        rule["prevent_self_review"] = True
    elif setting == "open":
        github.environment["deployment_branch_policy"]["custom_branch_policies"] = False

    with pytest.raises(KitError) as error:
        check(github)
    assert error.value.exit == 9
    assert github.tag is None


@pytest.mark.parametrize("branches", [
    {"total_count": 0, "branch_policies": []},
    {"total_count": 1, "branch_policies": [{"name": "*", "type": "branch"}]},
    {"total_count": 1, "branch_policies": [{"name": "main", "type": "tag"}]},
    {"total_count": 2, "branch_policies": [{"name": "main", "type": "branch"}, {"name": "other", "type": "branch"}]},
])
def test_only_the_main_branch_may_deploy(branches):
    github = GitHub()
    github.branches = branches
    with pytest.raises(KitError) as error:
        check(github)
    assert error.value.exit == 9
    assert github.tag is None


@pytest.mark.parametrize("setting", ["empty", "wrong-user", "old-environment", "rejected", "unavailable"])
def test_an_environment_name_alone_cannot_prove_approval(setting):
    github = GitHub()
    check(github)
    first = github.approvals[0]
    if setting == "empty":
        github.approvals.clear()
    elif setting == "wrong-user":
        first["user"]["id"] = 10
    elif setting == "old-environment":
        first["environments"][0]["id"] = 99
    elif setting == "rejected":
        github.approvals.append(dict(first, state="rejected"))
    elif setting == "unavailable":
        github.responses["GET", APPROVALS] = 503, {"private": "synthetic response must stay out of logs"}
    with pytest.raises(KitError) as error:
        check(github, reserve=True)
    assert error.value.exit == 9
    assert "synthetic response" not in error.value.message
    assert github.tag is None


def test_reservation_cannot_be_reused_after_cancellation_or_at_a_new_commit():
    github = GitHub()
    check(github)
    assert github.tag is None
    check(github, reserve=True)
    assert github.tag == {"ref": SPENT, "object": {"type": "commit", "sha": SHA}}
    for sha in (SHA, "b" * 40):
        context = dict(CONTEXT, GITHUB_SHA=sha, GITHUB_WORKFLOW_SHA=sha)
        with pytest.raises(KitError) as error:
            check(github, context=context)
        assert error.value.exit == 8
    assert len([request for request in github.requests if request[0] == "POST"]) == 1


def test_concurrent_reservations_have_one_winner():
    github = GitHub()
    github.race = Barrier(2)

    def attempt(_):
        try:
            check(github, reserve=True)
        except KitError as error:
            return error.exit
        return 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(attempt, range(2))) == [0, 8]


@pytest.mark.parametrize("response", [(422, {}), (503, {}), (201, {"ref": SPENT})])
def test_uncertain_api_creation_starts_no_reading(response):
    github = GitHub()
    github.responses["POST", CREATE] = response
    with pytest.raises(KitError) as error:
        check(github, reserve=True)
    assert error.value.exit != 8
    assert github.tag is None


def test_lost_confirmation_never_releases_a_successfully_created_reservation():
    github = GitHub()

    def lose_confirmation(method, route, body=None):
        status, result = github(method, route, body)
        return (503, None) if method == "POST" else (status, result)

    with pytest.raises(KitError) as error:
        evaluator_admission.admit(CONTEXT, lose_confirmation, reserve=True)
    assert error.value.exit == 6
    assert github.tag["ref"] == SPENT

    with pytest.raises(KitError) as retry_error:
        check(github)
    assert retry_error.value.exit == 8
    assert [request[0] for request in github.requests if request[0] != "GET"] == ["POST"]


def test_the_owner_procedure_names_what_admission_and_the_workflow_require():
    """docs/held-out-reading.md is the owner's procedure: it must name the settings and files the code checks."""
    procedure = (WORKFLOW.parents[2] / "docs" / "held-out-reading.md").read_text(encoding="utf-8")
    workflow = yaml.safe_load(WORKFLOW.read_text())
    reading = workflow["jobs"]["held-out-reading"]
    [publish] = [step for step in reading["steps"] if step.get("id") == "publish"]
    for fact in (
        f"`{evaluator_admission.ENVIRONMENT}`",
        f"`{evaluator_admission.OWNER}`",
        f"`{evaluator_admission.SPENT_REF}`",
        f"`{publish['with']['name']}`",
        "`aggregate.json`", "`aggregate.md`", "`review.json`",
        "`examples/NAME.py`", "`CANDIDATES`",
        "Prevent self-review", "Selected branches and tags", "Approve and deploy",
        "review import", "Record",
    ):
        assert fact in procedure, fact
    for page in (
        "https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments",
        "https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/review-deployments",
        "https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments",
    ):
        assert page in procedure, page
    rows = {line.split("|")[1].strip(): line for line in procedure.splitlines() if line.startswith("| ")}
    assert "Off" in rows["Prevent self-review"]
    assert "One reviewer only" in rows["Required reviewers"] and str(evaluator_admission.OWNER_ID) in rows["Required reviewers"]
    assert "branch `main`" in rows["Deployment branches and tags"] and "No tag rule" in rows["Deployment branches and tags"]
