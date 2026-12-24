from repast4py.context import SharedContext

from casmsocial.sim_time import SimTime


class Environment:
    """Base class for all environments.

    A model run calls ``setup()`` once, after the model's ``build_context()``
    and before the first ``step()``. It calls ``step()`` every tick and
    ``teardown()`` once at the end of the run. ``setup()`` and ``teardown()``
    do nothing by default.
    """

    def __init__(self, name):
        self.name = name

    def setup(self) -> None:
        """Prepare the environment, once the population and places exist."""
        return None

    def teardown(self) -> None:
        """Release what ``setup()`` prepared."""
        return None

    def step(self, context: SharedContext, cal: SimTime) -> None:
        raise NotImplementedError("Subclasses should implement this method")

    def at_end(self, context: SharedContext, cal: SimTime) -> None:
        raise NotImplementedError("Subclasses should implement this method")
