"""Symmetric Hadamard matrices by order: the board entries that give one, and the block about one order.

Two arrays make a symmetric Hadamard matrix of order 4n from a quadruple of the
board: the propus array (site/propus.py), for a symmetric row and two equal
rows, and the array of site/twisted.py, for rows tied by a multiplier s with
s² = 1 other than 1 and −1. An order for which the board has such a quadruple is
held by the board, and every other order has the state that
baselines/hadamard-orders.json gives it.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import propus
import twisted
from orders import STATES, SYMMETRIC, esc, marks

if TYPE_CHECKING:
    from orders import OrderStates
    from references import Bibliography
    from verify.common import JSONObject

# The anchor of the block on the page of the board cell for any quadruple at n.
ANCHOR = "symmetric"


def symmetric_rows(rows: Sequence[Sequence[int]]) -> str:
    """One letter for each row: s if x(−k) = x(k) for every k, · otherwise.

    The verifier names one type for each row, and the row of length 1 is both
    symmetric and skew, so the propus array is given this pattern instead.
    """
    return "".join("s" if all(row[k] == row[-k] for k in range(len(row))) else "·" for row in rows)


def form(rows: Sequence[Sequence[int]]) -> str | None:
    """The array that makes a symmetric Hadamard matrix of a quadruple: propus, twisted, or None for neither.

    A quadruple that fits both gets the propus array. The page text of the
    array for tied rows holds at odd n, so that array is used only there.
    """
    if propus.shape(rows, symmetric_rows(rows)):
        return "propus"
    return "twisted" if len(rows[0]) % 2 and twisted.shape(rows) else None


def chosen_entries(states: OrderStates) -> dict[int, str]:
    """The entry whose symmetric array is written for each order the board holds: the smallest id."""
    return {order: min(s[SYMMETRIC]["entries"]) for order, s in states.items() if s[SYMMETRIC]["state"] == "board"}


def block(
    data: JSONObject,
    order: int,
    info: JSONObject,
    entry: tuple[str, str] | None,
    bib: Bibliography,
    prefix: str = "../",
) -> tuple[str, set[str]]:
    """The block about the symmetric Hadamard matrix of one order, and the keys it cites.

    entry is the id of the chosen entry and its form, for an order the board
    holds. For any other order the block states what the cited sources have,
    and for one settled after the list of open orders it names both.
    """
    t, state, record = data["types"][SYMMETRIC], info["state"], info["record"]
    keys: set[str]
    if state == "board":
        if entry is None:
            raise ValueError(f"the board holds a symmetric Hadamard matrix of order {order} but no entry was chosen")
        ident, kind = entry
        keys = set(propus.ARRAY_SOURCES)
        cites = marks(bib, keys, prefix)
        link = f'<a href="{prefix}entries/{esc(ident)}.html">{esc(ident)}</a>'
        if kind == "propus":
            file = propus.file_name(ident)
            made = f"the propus array {cites} of the board entry {link}, which has a symmetric row and two equal rows"
        else:
            file = twisted.file_name(ident)
            made = (
                f"the array on the page of the board entry {link}, a variant of the propus array {cites} for rows "
                "tied by a multiplier"
            )
        text = (
            f'<p>Construction: {made}.</p><p><a href="{prefix}{file}" download>Download the matrix</a>: one row per '
            f"line, + for 1 and - for −1. The build checks H = H<sup>T</sup> and H H<sup>T</sup> = {order}I exactly "
            "before it writes the file.</p>"
        )
    else:
        listed = set(t["listed_open_sources"])
        keys = listed if state == "open" else set(record["sources"] if record else t["known_sources"])
        date = max(data["sources"][key]["as_of"] for key in keys)
        words = "no symmetric Hadamard matrix of this order is known."
        if state == "known":
            words = "a symmetric Hadamard matrix of this order is known."
            if record:
                before = max(data["sources"][key]["as_of"] for key in listed)
                words += f" The order is open in {marks(bib, listed, prefix)}, dated {before}."
            words += " The board has no matrix file for it."
        text = f"<p>According to {marks(bib, keys, prefix)}, dated {date}, {words}</p>"
        keys = keys | listed if record else keys
    return (
        f'<h2 id="{ANCHOR}">Symmetric Hadamard matrix of order {order}</h2>'
        f'<p><span class="tag">{esc(STATES[state][0])}</span></p>{text}',
        keys,
    )
