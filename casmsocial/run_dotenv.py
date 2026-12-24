"""Load the ``.env`` file that belongs to the current run."""

import dotenv


def load_run_dotenv() -> bool:
    """Load the nearest ``.env``, searching upward from the working directory.

    ``dotenv.load_dotenv()`` with no path searches upward from the file that
    calls it. Called from casmsocial that is casmsocial's own folder, so the
    ``.env`` of a model repository built on casmsocial would never be found.

    Variables already set in the environment win over the file.

    Returns:
        Whether a ``.env`` file set at least one variable.
    """
    path = dotenv.find_dotenv(usecwd=True)
    if not path:
        return False
    return dotenv.load_dotenv(path)
