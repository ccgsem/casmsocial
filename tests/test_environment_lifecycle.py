"""A model run sets up, steps and tears down its environment."""

import duckdb
import pytest
from mpi4py import MPI
from repast4py.parameters import init_params

from casmsocial.casmpop import CasmPop, SimEnvironment
from casmsocial.environment import Environment
from casmsocial.model import Model
from casmsocial.person import Person
from scripts.create_mvp_ducklake import create_mvp_tables


class _RecordingEnvironment(SimEnvironment):
    def __init__(self, calls):
        super().__init__("recording")
        self.calls = calls

    def setup(self):
        model = Model.get_model()
        assert model.places_proj.get_local_places(), "places must exist before setup()"
        self.calls.append("setup")

    def step(self, context, cal):
        self.calls.append("step")
        super().step(context, cal)

    def teardown(self):
        self.calls.append("teardown")


class _LateBuildModel(CasmPop):
    """Does more work after the base build_context(), as derived models do."""

    def build_context(self):
        super().build_context()
        self.get_environment().calls.append("build_context finished")


class _EarlySetupModel(CasmPop):
    """Needs its environment set up inside build_context()."""

    def build_context(self):
        super().build_context()
        self.setup_environment()
        self.get_environment().calls.append("build_context finished")


@pytest.fixture
def run_model(tmp_path, monkeypatch):
    """Run a model on the MVP tables for three hourly ticks."""
    params = init_params("config/mvp.yaml", "{}")
    params["duration.hours"] = 3
    params["observers.output_dir"] = str(tmp_path)
    conn = duckdb.connect(":memory:")
    create_mvp_tables(conn)

    def use_test_data_resources(model):
        model.data_path = tmp_path
        model.conn = conn

    monkeypatch.setattr(CasmPop, "_set_data_resources", use_test_data_resources)
    previous_model = Model.get_model()
    previous_engine = Person.getBehaviorEngine()
    previous_environment = CasmPop.get_environment()
    previous_names = CasmPop.get_activity_names()
    previous_planned_names = CasmPop.get_planned_activity_names()
    previous_data_type = CasmPop._CasmPop__activities_data_type
    CasmPop.register_activity_names([])
    CasmPop.register_planned_activity_names([])
    CasmPop._CasmPop__activities_data_type = None

    def run(model_class, environment):
        CasmPop.register_environment(environment)
        model_class(MPI.COMM_SELF, dict(params)).start()

    yield run

    CasmPop.register_activity_names(previous_names)
    CasmPop.register_planned_activity_names(previous_planned_names)
    CasmPop._CasmPop__activities_data_type = previous_data_type
    CasmPop.register_environment(previous_environment)
    Person.registerBehaviorEngine(previous_engine)
    Model.theModel = previous_model
    conn.close()


def _without_steps(calls):
    first, last = calls.index("step"), len(calls) - calls[::-1].index("step")
    assert set(calls[first:last]) == {"step"}
    return [*calls[:first], "steps", *calls[last:]]


def test_run_sets_up_after_build_context_and_tears_down_at_end(run_model):
    calls = []
    run_model(_LateBuildModel, _RecordingEnvironment(calls))
    assert _without_steps(calls) == ["build_context finished", "setup", "steps", "teardown"]


def test_model_can_set_up_its_environment_early_without_a_second_setup(run_model):
    calls = []
    run_model(_EarlySetupModel, _RecordingEnvironment(calls))
    assert _without_steps(calls) == ["setup", "build_context finished", "steps", "teardown"]


def test_environment_reused_by_a_second_model_is_set_up_again():
    calls = []
    environment = _RecordingEnvironment(calls)
    environment.setup = lambda: calls.append("setup")
    previous_environment = CasmPop.get_environment()
    try:
        CasmPop.register_environment(environment)
        for _ in range(2):
            model = CasmPop.__new__(CasmPop)
            model.params = {}
            model.setup_environment()
            model._teardown_environment()
    finally:
        CasmPop.register_environment(previous_environment)
    assert calls == ["setup", "teardown", "setup", "teardown"]


def test_base_environment_does_not_require_setup_or_teardown():
    environment = Environment("base")
    environment.setup()
    environment.teardown()
