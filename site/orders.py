"""Existence of Hadamard, skew-Hadamard, and symmetric Hadamard matrices by order, from cited sources.

baselines/hadamard-orders.json records, for each matrix type, the orders that
none of the cited sources gives a matrix and the later statements about them.
This module checks that file, joins it with the verified entries of the board
and with the stored matrices of baselines/skew-matrices.json, and renders the
three order columns of the front-page grid and the sentence that describes it.
"""

import html
import json
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Annotations are evaluated lazily, so this module still imports only the standard library.
    from references import Bibliography
    from verify.common import JSON, JSONObject, PathLike

type OrderStates = dict[int, dict[str, JSONObject]]
"""The state of each order for each matrix type, as table() returns it."""

DATA = Path(__file__).resolve().parents[1] / "baselines/hadamard-orders.json"
MATRICES = Path(__file__).resolve().parents[1] / "baselines/skew-matrices.json"
SYMMETRIC = "symmetric-hadamard"
TYPES = ("hadamard", "skew-hadamard", SYMMETRIC)
TYPE_NAMES = {"hadamard": "Hadamard", "skew-hadamard": "skew-Hadamard", SYMMETRIC: "symmetric Hadamard"}
# The state of an order for one type, as displayed, with the grid's cell class.
STATES = {
    "board": ("on board", "exists verified-on-board"),
    "known": ("known", "exists"),
    "verified": ("verified", "exists"),
    "open": ("open", "unresolved"),
}
STATE_WORDS = {
    "board": "a verified matrix is on this board",
    "known": "known according to the cited sources, not held on this board",
    "verified": "the site holds a matrix file that the build checks exactly",
    "open": "open according to the cited sources",
}
# A Hadamard order whose only matrix on the site is a stored skew-Hadamard matrix is in state verified.
HELD_AS_SKEW = (
    "the site holds a skew-Hadamard matrix of this order, which is also a Hadamard matrix, "
    "and the build checks it exactly"
)
# The board cell a grid existence cell links to, by type. The symmetric Hadamard matrices have no track of their own.
CELL_TRACKS = {"hadamard": "general", "skew-hadamard": "skew-sds"}
# The name of each order column in the column filter: its track, or its type when it has no track.
COLUMNS = {name: CELL_TRACKS.get(name, name) for name in TYPES}
# The board has cells for every n up to this value, the last row of the grid (verify.common.BOARD_MAX_N).
BOARD_MAX_N = 300
# The tracks with a cell at even n, where no row is skew (verify.common.EVEN_TRACKS).
EVEN_TRACKS = ("williamson", "general")
ORIGINS = ("sagemath", "repository", "board", "found", "product")
# What a stored matrix of origin found records besides the fields of every stored matrix,
# and what each array it can name adds.
FOUND_FIELDS = ("date", "contributors", "array", "rows", "multiplier", "row_sums", "search", "checked")
ARRAY_FIELDS = {
    "williamson8": ("block_signs",),
    "bordered": ("group",),
    "bordered8": ("derivation",),
    "quaternary": ("deposit",),
}
# The first sources of a found matrix from Kline's construction: the two releases that give it and the
# census that states it. Its deposit field names the published record of the rows and the matrix.
QUATERNARY_SOURCES = ("kline2026real", "kline2026odd", "djokovic2026skew")
# The third and fourth sources of a bordered matrix whose rows are unions of classes of a field: the release
# that gives such rows on a smaller field and the one whose theorem extends them. Its report field names the
# publication that reports the matrix.
CLASS_SOURCES = ("kline2026order", "kline2026skew")
# What a stored matrix of origin product records besides the fields of every stored matrix, the keys
# of its parameters, and its first three sources: the source of the construction, the source its list
# of orders credits for those orders, and the source of the name amicable Hadamard matrices.
PRODUCT_FIELDS = ("date", "contributors", "field", "checked")
PRODUCT_PARAMETERS = ("from_order", "amicable_order", "q")
PRODUCT_SOURCES = ("wallis1970configurations", "williamson1944hadamard", "wallis1971amicable")


def has_cell(n: int, track: str) -> bool:
    """Whether the board has a cell for the track at n: every track at odd n, those without a skew row at even n."""
    return n <= BOARD_MAX_N and (n % 2 == 1 or track in EVEN_TRACKS)


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def load_data(path: PathLike = DATA) -> JSON:
    return json.loads(Path(path).read_text())


def in_range(data: JSONObject) -> range:
    r = data["range"]
    return range(r["min"], r["max"] + 1, r["step"])


def validate(data: JSONObject, bib: Bibliography) -> JSONObject:
    """Raise ValueError unless the data file is consistent and every source has a reference."""
    orders = in_range(data)
    if (data["range"]["min"], data["range"]["step"]) != (4, 4) or data["range"]["max"] % 4:
        raise ValueError("hadamard-orders: the range must be the multiples of 4 from 4")
    cited = set()
    if set(data["types"]) != set(TYPES):
        raise ValueError(f"hadamard-orders: the types must be {listing(TYPES)}")
    for name, t in data["types"].items():
        listed, current = t["listed_open"], t["open"]
        for label, values in (("listed_open", listed), ("open", current)):
            if values != sorted(set(values)) or any(o not in orders for o in values):
                raise ValueError(f"hadamard-orders: {name} {label} is not a sorted list in range")
        settled = []
        for record in t["since"]:
            if record["status"] not in ("board", "reported", "found"):
                raise ValueError(f"hadamard-orders: unknown status {record['status']}")
            if record["status"] == "board" and not record.get("entry_ids"):
                raise ValueError("hadamard-orders: a board record names its entries")
            if record["status"] in ("reported", "found") and not record["sources"]:
                raise ValueError("hadamard-orders: a reported or found order names a source")
            settled.extend(record["orders"])
            cited.update(record["sources"])
            cited.update(bib.keys_in(record["note"]))
        if len(settled) != len(set(settled)) or not set(settled) <= set(listed):
            raise ValueError(f"hadamard-orders: {name} since must partition part of listed_open")
        if sorted(set(listed) - set(settled)) != current:
            raise ValueError(f"hadamard-orders: {name} open is not listed_open without since")
        if not t["known_sources"] or not t["listed_open_sources"]:
            raise ValueError(f"hadamard-orders: {name} lacks sources")
        cited.update(t["known_sources"])
        cited.update(t["listed_open_sources"])
    missing = sorted(key for key in cited | set(data["sources"]) if key not in bib.entries)
    if missing:
        raise ValueError(f"hadamard-orders: sources without a reference: {missing}")
    undated = sorted(cited - set(data["sources"]))
    if undated:
        raise ValueError(f"hadamard-orders: cited sources without a date: {undated}")
    return data


def load_matrices(path: PathLike = MATRICES) -> JSON:
    return json.loads(Path(path).read_text())


def beyond_range(data: JSONObject, order: int) -> bool:
    """Whether an order is a multiple of 4 above the range of the orders file, which the grid does not show."""
    return order > data["range"]["max"] and order % data["range"]["step"] == 0


def beyond_state() -> JSONObject:
    """The state of a skew-Hadamard order above the range that has a found matrix, in the form table() gives."""
    return {"state": "verified", "listed_open": False, "record": None, "entries": []}


def validate_matrices(doc: JSONObject, data: JSONObject, bib: Bibliography) -> dict[int, JSONObject]:
    """The stored skew-Hadamard matrices by order. Raises ValueError unless the file is consistent.

    The orders are distinct and not open, and every source, software key,
    deposit and note marker has a reference. A matrix of origin found has the
    fields of FOUND_FIELDS and those of its array; one from Kline's
    construction is above the range and has the sources QUATERNARY_SOURCES
    first. A record with classes is a bordered one with a report and the
    sources CLASS_SOURCES after those of the array. An order in range has a file, and if
    it is found, its order and date are those of a record of status found in
    the orders file; no other order in range has such a record. An order above
    the range is a found matrix or a product without a file, which the orders
    file does not mention: the build rebuilds it from its record or checks its
    factors. A product has the fields of PRODUCT_FIELDS, the parameters of
    PRODUCT_PARAMETERS, the sources PRODUCT_SOURCES first, and an outer factor
    that is a board entry or a stored matrix not itself a product. The files
    themselves, the rows of a found matrix and the factors of a product are
    checked when the build reads them.
    """
    stored: dict[int, JSONObject] = {}
    is_open = set(data["types"]["skew-hadamard"]["open"])
    since = data["types"]["skew-hadamard"]["since"]
    dates = {order: x["date"] for x in since if x["status"] == "found" for order in x["orders"]}
    for record in doc["matrices"]:
        order = record["order"]
        beyond = beyond_range(data, order)
        if order in stored or not (beyond or order in in_range(data)) or order in is_open:
            raise ValueError(f"skew-matrices: order {order} is repeated, out of range or open")
        if beyond and (record["origin"] not in ("found", "product") or "file" in record):
            raise ValueError(
                f"skew-matrices: order {order} is above the range and is not a found matrix or a product without a file"
            )
        if record["origin"] == "product" and (
            not beyond
            or any(not record.get(field) for field in PRODUCT_FIELDS)
            or sorted(record["parameters"]) != sorted(PRODUCT_PARAMETERS)
            or tuple(record["sources"][:3]) != PRODUCT_SOURCES
        ):
            raise ValueError(f"skew-matrices: order {order} is not a product above the range with its fields")
        if not beyond and record.get("file") != f"matrices/skew/skew-{order}.txt.xz":
            raise ValueError(f"skew-matrices: unexpected file name for order {order}")
        if record["origin"] not in ORIGINS or not record["sources"] or not record["generated"]:
            raise ValueError(f"skew-matrices: order {order} lacks an origin, a source or how it was generated")
        # A board record names its entry, and a product may name the entry of its outer factor.
        entry_ok = record["origin"] == "product" or (record["origin"] == "board") == ("entry" in record)
        if not entry_ok or (record["origin"] in ("sagemath", "repository")) != ("software" in record):
            raise ValueError(f"skew-matrices: order {order} names an entry or a software key that its origin lacks")
        if not beyond and (record["origin"] == "found") != (order in dates):
            raise ValueError(f"skew-matrices: order {order} is found in one of the two baseline files only")
        if record["origin"] == "found" and (
            record.get("array") not in ARRAY_FIELDS
            or any(not record.get(field) for field in (*FOUND_FIELDS, *ARRAY_FIELDS[record["array"]]))
            or record["date"] != dates.get(order, record["date"])
        ):
            raise ValueError(f"skew-matrices: order {order} lacks a field of a found matrix or has another date")
        if record.get("array") == "quaternary" and (
            not beyond or tuple(record["sources"][:3]) != QUATERNARY_SOURCES or record["origin"] != "found"
        ):
            raise ValueError(f"skew-matrices: order {order} is not a found matrix above the range with its sources")
        if ("classes" in record) != ("report" in record) or (
            "classes" in record
            and (record.get("array") != "bordered" or tuple(record["sources"][2:4]) != CLASS_SOURCES)
        ):
            raise ValueError(f"skew-matrices: order {order} is not a bordered matrix from classes with its sources")
        keys = [
            *record["sources"],
            *bib.keys_in(record.get("note", "")),
            *bib.keys_in(record.get("credits", "")),
            record.get("software", record["sources"][0]),
            record.get("deposit", record["sources"][0]),
            record.get("report", record["sources"][0]),
        ]
        missing = sorted(key for key in keys if key not in bib.entries)
        if missing:
            raise ValueError(f"skew-matrices: sources without a reference: {missing}")
        stored[order] = record
    for order, record in stored.items():
        outer = stored.get(record["parameters"]["from_order"]) if record["origin"] == "product" else None
        if record["origin"] == "product" and "entry" not in record and (not outer or outer["origin"] == "product"):
            raise ValueError(
                f"skew-matrices: the outer factor of order {order} is not a stored matrix of another origin"
            )
    if set(dates) - set(stored):
        raise ValueError(f"skew-matrices: no stored matrix for the found orders {sorted(set(dates) - set(stored))}")
    return stored


def board_holdings(results: dict[str, JSONObject]) -> dict[int, dict[str, list[str]]]:
    """The verified quadruples of the board by order 4n and matrix type.

    Every quadruple gives a Hadamard matrix of order 4n through the
    Goethals-Seidel array, and one with a skew block gives a skew-Hadamard matrix.
    One that fits an array of site/symmetric.py gives a symmetric Hadamard matrix.
    """
    # That module reads this one, so it is imported when the function runs.
    from symmetric import form

    held: dict[int, dict[str, list[str]]] = {}
    for ident, x in results.items():
        if x["type"] != "quadruple":
            continue
        slot = held.setdefault(4 * x["n"], {name: [] for name in TYPES})
        slot["hadamard"].append(ident)
        if "skew-sds" in x["tracks"]:
            slot["skew-hadamard"].append(ident)
        if form(x["canonical_rows"]):
            slot[SYMMETRIC].append(ident)
    return held


def table(data: JSONObject, results: dict[str, JSONObject], stored: Collection[int] | None = None) -> OrderStates:
    """The state of every order in range: {order: {type: {...}}}.

    For Hadamard matrices a state is board when the board holds a verified
    matrix of the order, otherwise open as the data file says, otherwise
    verified when stored lists the order, since a skew-Hadamard matrix is a
    Hadamard matrix, otherwise known; an order announced after the cited lists
    is known, and its cell names the date.
    For skew-Hadamard matrices it is board, open, or verified:
    every order that is neither open nor held by the board has a stored matrix
    in baselines/skew-matrices.json, which is what stored lists, and the build
    checks that matrix exactly. Raises ValueError if such an order has none.
    For symmetric Hadamard matrices it is board, open, or known.
    """
    if stored is None:
        stored = [x["order"] for x in load_matrices()["matrices"]]
    held = board_holdings(results)
    out: OrderStates = {}
    for order in in_range(data):
        out[order] = {}
        for name in TYPES:
            t = data["types"][name]
            record = next((x for x in t["since"] if order in x["orders"]), None)
            entries = sorted(held.get(order, {}).get(name, []))
            if record and record["status"] == "board" and not set(record["entry_ids"]) <= set(entries):
                raise ValueError(
                    f"hadamard-orders: the board does not hold {record['entry_ids']} "
                    f"as {name} matrices of order {order}"
                )
            if entries:
                state = "board"
            elif order in t["open"]:
                state = "open"
            elif name == "skew-hadamard":
                if order not in stored:
                    raise ValueError(f"skew-matrices: no stored matrix of order {order}, which is not open")
                state = "verified"
            elif name == "hadamard" and order in stored:
                state = "verified"
            else:
                state = "known"
            out[order][name] = {
                "state": state,
                "listed_open": order in t["listed_open"],
                "record": record,
                "entries": entries,
            }
    return out


def marks(bib: Bibliography, keys: Iterable[str], prefix: str = "") -> str:
    return " ".join(bib.mark(key, prefix) for key in sorted(set(keys), key=bib.number.__getitem__))


def state_cell(
    order: int,
    name: str,
    info: JSONObject,
    href: str | None,
    text: str | int | None = None,
    new: bool = False,
    board: JSONObject | None = None,
) -> str:
    """One table cell for an order and a type, in the grid's cell style.

    Without href the cell is not a link. With new set, the cell carries the grid's new-result marker. board, when
    given, describes the board cell the grid cell links to: its class count
    (named in the tooltip when the board holds a matrix of this type; the cell
    shows only the order), whether it contradicts
    a published result, the words appended to the tooltip, and the attributes
    the grid filters read.
    """
    label, classes = STATES[info["state"]]
    words = HELD_AS_SKEW if name == "hadamard" and info["state"] == "verified" else STATE_WORDS[info["state"]]
    spoken = f"{TYPE_NAMES[name]} matrix of order {order}: {words}"
    record = info.get("record")
    filled = info["listed_open"] and info["state"] in ("board", "verified")
    if filled:
        spoken += "; none of the cited sources gives a matrix of this order" + (
            f", and this one dates from {record['date']}" if record else ""
        )
    elif record and info["state"] == "known":
        spoken += f"; announced on {record['date']}"
    board = board or {}
    data = dict(board.get("data", {}))
    # The origin filter asks who settled the order, not who supplied the board cell's rows:
    # an order the sources listed as open and the board now holds takes the board cell's
    # origins, an order with a matrix found for this board is a challenge result, an order
    # known from the sources is a literature result, and an open order has no origin.
    if info["state"] == "board" and info["listed_open"]:
        pass
    elif (record and record["status"] == "found") or (name == SYMMETRIC and new):
        data["origins"] = "participant-result"
    elif info["state"] in ("board", "known") or (info["state"] == "verified" and not info["listed_open"]):
        data["origins"] = "published-import"
    else:
        data["origins"] = ""
    attrs = "".join(f' data-{key}="{esc(value)}"' for key, value in data.items())
    count = board.get("count", "") if info["state"] == "board" else ""
    if board.get("contradicted") and info["state"] == "board":
        classes += " contradicted"
    if board.get("words"):
        spoken += f"; {board['words']}"
    new = new or board.get("new", False)
    marker = '<span class="participant" title="New result"></span>' if new else ""
    if new:
        spoken += "; new result of this board"
    if count and count not in spoken:
        spoken += f"; {count}"
    tag, link = ("a", f' href="{esc(href)}"') if href else ("span", "")
    return (
        f'<td class="{classes}" data-type="{name}" data-order="{order}" '
        f'data-state="{info["state"]}"{attrs}><{tag} class="cell"{link} '
        f'aria-label="{esc(spoken)}" title="{esc(spoken)}"><span>{esc(text or label)}'
        f"</span>{marker}</{tag}></td>"
    )


def order_href(n: int, name: str, state: str = "") -> str | None:
    """The page an order cell of row n links to.

    It is the board cell of the type's track where there is one. At even n no
    quadruple has a skew block, so a skew-Hadamard order has a page of its own.
    A Hadamard order in state verified is held as a stored skew-Hadamard
    matrix, so its cell links to the page of that skew-Hadamard order. A
    symmetric Hadamard order has a block on the page of the cell for any
    quadruple.
    """
    if name == SYMMETRIC:
        return f"cells/n{n}-{CELL_TRACKS['hadamard']}.html#symmetric" if has_cell(n, "general") else None
    if name == "hadamard" and state == "verified":
        return order_href(n, "skew-hadamard")
    if has_cell(n, CELL_TRACKS[name]):
        return f"cells/n{n}-{CELL_TRACKS[name]}.html"
    return f"orders/skew-{4 * n}.html" if name == "skew-hadamard" else None


def grid_cells(
    n: int,
    states: OrderStates,
    new_skew: Collection[int] = (),
    board: dict[str, JSONObject] | None = None,
    new_symmetric: Collection[int] = (),
) -> str:
    """The three order cells of the front-page grid row of n, showing the order 4n.

    Each links to the board cell of n for its type where there is one: any
    quadruple for a Hadamard or a symmetric Hadamard matrix, a quadruple with a
    skew block for a skew-Hadamard matrix. A Hadamard order held only as a stored skew-Hadamard
    matrix links to the page of that skew-Hadamard order instead. Its colour is
    the state of the order, so a skew-Hadamard order with a matrix from another
    construction is not shown as open while the board's cell is unresolved. A type with no board cell of its own
    at n, which is the symmetric Hadamard type, and the skew-Hadamard type at even n, carries the attributes the
    grid filters read: the name of the column, and whether the order is settled.

    new_skew holds the n whose skew-Hadamard order is a featured existence
    result of this board; that cell gets the new-result marker, and so does a
    skew-Hadamard order whose matrix was found for this board (status found in
    the data file). new_symmetric holds the n whose symmetric Hadamard order is
    one. board maps a type to the description of its board cell that state_cell
    takes.
    """
    order = 4 * n
    board = dict(board or {})
    for name in TYPES:
        if name not in CELL_TRACKS or not has_cell(n, CELL_TRACKS[name]):
            status = "unresolved" if states[order][name]["state"] == "open" else "exists"
            board[name] = {"data": {"track": COLUMNS[name], "status": status}}
    return "".join(
        state_cell(
            order,
            name,
            states[order][name],
            order_href(n, name, states[order][name]["state"]),
            text=order,
            new=(name == "skew-hadamard" and (n in new_skew or found(states[order][name])))
            or (name == SYMMETRIC and n in new_symmetric),
            board=board.get(name),
        )
        for name in TYPES
    )


def found(info: JSONObject) -> bool:
    """Whether the matrix of an order was found for this board without being a board quadruple."""
    record = info.get("record")
    return record is not None and record["status"] == "found"


def listing(values: Iterable[object]) -> str:
    """Orders joined as prose: "1, 2 and 3"."""
    words = [str(v) for v in values]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def intro(data: JSONObject) -> str:
    """The one-sentence description of the front-page grid."""
    return (
        "For each block order n, the board records known Hadamard, skew-Hadamard, and symmetric Hadamard matrices of "
        "order 4n, and gives counts or current lower bounds for equivalence classes in four circulant families."
    )
