"""The public build cannot run site-specific accelerated templates."""
PROJECT = "!private-site-disabled!"
WINDOW = "!private-window-disabled!"
PROFILE = ORIG_MOD = "unavailable"
COMMAND = "bash hto-v1.sh"
BINDINGS = {"potential_hash": "unavailable"}
RECIPES = frozenset()
SCRIPT = b""


def unavailable(*args, **kwargs):
    raise ValueError("Private site execution profile unavailable")


variant = prepare = confirmation_text = unavailable


def check_switch(records, fast, project, parent, actor, record, confirmation):
    if fast or confirmation is not None or any("hto_confirmation" in item for item in records):
        unavailable()
