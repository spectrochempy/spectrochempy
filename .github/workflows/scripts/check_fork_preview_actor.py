"""Authorize both the original actor and the actor starting this attempt."""

import json
import os
import re

from transfer_rtd_results import request

ALLOWED_IDS = {2428474, 10098314}
LOGIN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?\Z")


def authorize(initial_id, triggering_login, token):
    if initial_id not in {str(value) for value in ALLOWED_IDS}:
        raise ValueError("Initial actor is not authorized")
    if not LOGIN.fullmatch(triggering_login):
        raise ValueError("Invalid triggering actor login")
    url = f"https://api.github.com/users/{triggering_login}"
    with request(url, token) as response:
        actor = json.load(response)
    if (
        not isinstance(actor, dict)
        or not isinstance(actor.get("login"), str)
        or actor["login"].casefold() != triggering_login.casefold()
        or not isinstance(actor.get("id"), int)
        or isinstance(actor.get("id"), bool)
        or actor["id"] not in ALLOWED_IDS
    ):
        raise ValueError("Triggering actor is not authorized")


def main():
    authorize(
        os.environ["INITIAL_ACTOR_ID"],
        os.environ["TRIGGERING_ACTOR"],
        os.environ["GH_TOKEN"],
    )


if __name__ == "__main__":
    main()
