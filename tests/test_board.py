from copy import deepcopy

import pytest

from verify.board import check_consistency, load, summary
from verify.census_engine import best_census, good_census, small_exact, williamson_census
from verify.common import ROOT, TRACKS, read_json


@pytest.fixture(scope="module")
def board():
    return load(reproduce=False)


def test_no_false_empty_inherited_to_parent(board):
    d, r, b = board
    s = summary(d, r, b)
    lookup = {(c["n"], c["stratum"]): c for c in s["cells"]}
    assert lookup[101, "skew-sds"]["status"] == "unresolved"
    assert lookup[67, "good"]["status"] == "empty"
    assert lookup[67, "good"]["tier"] is None
    assert lookup[67, "good"]["empty_basis"] == ["unreplayed-census"]
    assert lookup[65, "good"]["status"] == "empty"
    assert lookup[65, "good"]["empty_basis"] == ["reproduced"]
    assert lookup[41, "good"]["status"] == "empty"
    assert lookup[41, "general"]["status"] == "exists"
    assert lookup[57, "good"]["status"] == "exists"
    assert lookup[57, "good"]["artifact_status"] == "verified-on-board"
    assert lookup[47, "good"]["empty_basis"] == ["literature", "reproduced", "unreplayed-census"]
    assert lookup[35, "williamson"]["status"] == "empty"
    assert lookup[47, "williamson"]["status"] == "empty"
    assert lookup[61, "good"]["status"] == "exists"
    assert lookup[59, "good"]["status"] == "empty"
    assert lookup[59, "good"]["tier"] == "reproduced"
    assert lookup[59, "good"]["empty_basis"] == ["reproduced", "unreplayed-census"]
    assert lookup[59, "skew-sds"]["status"] == "exists"  # kkss rows, not the empty good cell


def test_archived_claim_with_gaps_leaves_good_65_unresolved(board):
    """The cell at 65 is empty by the board's replayed census; the archived claim gives it no status."""
    d, r, b = board
    assert r["good-n65"]["bound"] == "exact" and r["good-n65-campaign"]["tier"] is None
    unreplayed = r | {"good-n65": r["good-n65"] | {"bound": "lower-bound", "tier": None}}
    cells = {(c["n"], c["stratum"]): c for c in summary(d, unreplayed, b)["cells"]}
    assert cells[65, "good"]["evidence"] == ["good-n65-campaign"]
    assert cells[65, "good"]["status"] == "unresolved" and cells[65, "good"]["empty_basis"] == []


def test_targets_and_import_tasks_separate(board):
    s = summary(*board)
    assert all(c["status"] == "unresolved" for c in s["research_targets"])
    assert all(c["status"] == "exists" and c["artifact_status"] == "published-not-imported" for c in s["import_tasks"])


def test_known_larger_constructions_and_impossible_g_orders_are_not_targets(board):
    stats = summary(*board)
    cells = {(c["n"], c["stratum"]): c for c in stats["cells"]}
    for n in (69, 85, 91, 129):
        assert cells[n, "williamson"]["status"] == "exists"
        assert cells[n, "williamson"]["artifact_status"] != "none"
        assert cells[n, "general"]["status"] == "exists"
    for n in (11, 17, 35, 39, 47, 53):
        assert cells[n, "kkss"]["status"] == "empty"
    assert cells[49, "kkss"]["status"] == "exists"
    assert cells[49, "kkss"]["sources"] == []
    assert [f["kind"] for f in cells[49, "kkss"]["flags"]] == ["contradicts-published-nonexistence"]
    assert "1802.00556" in cells[49, "kkss"]["contradicted"][0]["source"]["url"]
    assert cells[57, "kkss"]["status"] == "empty"
    assert cells[57, "kkss"]["empty_basis"] == ["reproduced", "unreplayed-census"]
    assert cells[57, "kkss"]["origins"] == ["participant-result"]
    # Spence's family: existence at 51 and 55 is published; 75 is published and unimported.
    for n in (51, 55, 63):
        assert any("Spence" in s["source"]["title"] for s in cells[n, "kkss"]["sources"])
    assert cells[75, "kkss"]["artifact_status"] == "verified-on-board"
    assert cells[59, "kkss"]["sources"] == []


def test_contradicted_claim_requires_verified_rows(board):
    d, r, b = board
    stale = [{**rec, "n": 57} if rec["status"] == "contradicted" else rec for rec in deepcopy(b)]
    with pytest.raises(ValueError, match="contradicted claim without verified rows"):
        check_consistency(d, r, stale)


def test_conflicting_claim_fails(board):
    d, r, b = board
    r = deepcopy(r)
    cert = deepcopy(r["good-n41-campaign"])
    cert["n"] = 13
    cert["id"] = "bad"
    r["bad"] = cert
    with pytest.raises(ValueError, match="conflict"):
        check_consistency(d, r, b)


@pytest.mark.parametrize("n,count", [(3, 1), (5, 1), (7, 3), (9, 1), (11, 3), (13, 6), (15, 11)])
def test_good_full_censuses(n, count):
    assert len(small_exact(n, "good")) == count


@pytest.mark.parametrize("stratum", TRACKS)
def test_order_one_census_covers_every_stratum(stratum):
    assert small_exact(1, stratum) == {((1,),) * 4}


@pytest.mark.parametrize(
    "n,count",
    [(17, 2), (19, 8), (21, 10), (23, 6), (25, 9), (27, 13), (29, 5), (31, 3)],
)
def test_good_c_censuses(n, count):
    assert len(good_census(n)) == count


@pytest.mark.parametrize(
    "n,count",
    [
        (3, 1),
        (5, 1),
        (7, 2),
        (9, 3),
        (11, 1),
        (13, 4),
        (15, 4),
        (17, 4),
        (19, 6),
        (21, 7),
        (23, 1),
        (25, 10),
        (27, 6),
        (29, 1),
        (31, 2),
    ],
)
def test_williamson_c_matches_holzmann_kharaghani_tayfeh_rezaie(n, count):
    assert len(williamson_census(n)) == count


def test_williamson_c_census_is_the_imported_classification(board):
    _, results, _ = board
    imported = {
        r["canonical_rows"]
        for r in results.values()
        if r["type"] == "quadruple" and r["n"] == 25 and "williamson" in r["tracks"]
    }
    assert williamson_census(25) == imported


def test_good_c_agrees_with_small_exact():
    assert good_census(15) == small_exact(15, "good")


def test_full_best43_census_gate():
    reps, secondary = best_census(43)
    assert len(reps) == 5
    assert secondary == {"branch_orbits": 20, "expanded_quadruples": 10080}


def test_published_292_is_verified_and_attributed(board):
    manifest = read_json(ROOT / "baselines/seed-manifest.json", max_bytes=4 * 1024 * 1024)
    artifacts = {r["id"]: r for r in manifest["artifacts"]}
    d, results, _ = board
    for ident in artifacts["published-skew-n73"]["representatives"]:
        assert "skew-sds" in results[ident]["tracks"]
        assert results[ident]["n"] == 73
        assert any("Đoković" in credit for credit in d[ident]["discovered_by"])
        assert {g["relation"] for g in results[ident]["contributions"]} == {"published-import"}


def test_participant_credit_does_not_change_evidence_status(board):
    d, r, b = board
    cells = {(c["n"], c["stratum"]): c for c in summary(d, r, b)["cells"]}
    for n in (53, 55, 61):
        cell = cells[n, "good"]
        assert cell["status"] == "exists"
        assert cell["origins"] == ["participant-result"]
        credit = cell["contributions"][0]
        assert credit["contributors"] == [{"name": "vxvware", "github": "vxvware"}]
        assert credit["publication_status"] == "unpublished"
        assert r[f"vxvware-good-n{n}"]["bound"] == "exact"
    correction = cells[49, "kkss"]
    assert correction["status"] == "exists" and correction["tier"] == "reproduced"
    assert correction["origins"] == ["participant-result"]
    assert correction["contributions"][0]["id"] == "kkss-49-correction"
    assert cells[33, "kkss"]["origins"] == ["independent-reproduction", "published-import"]
    assert cells[33, "kkss"]["artifact_status"] == "verified-on-board"
    best73 = cells[73, "best"]
    assert best73["status"] == "empty" and best73["tier"] == "reproduced"
    assert best73["empty_basis"] == ["reproduced"] and best73["censuses"] == ["best-n73"]
    assert r["best-n73"]["replay"]["units"]["classes"] == 512
    assert best73["origins"] == ["participant-result"]
    assert best73["contributions"][0]["contributors"][0]["name"] == "vxvware"
    williamson71 = cells[71, "williamson"]
    assert williamson71["status"] == "empty" and williamson71["tier"] == "reproduced"
    assert williamson71["empty_basis"] == ["reproduced"] and williamson71["censuses"] == ["williamson-n71"]
    assert williamson71["origins"] == ["participant-result"]
    assert cells[73, "skew-sds"]["origins"] == ["participant-result", "published-import"]
    assert cells[41, "good"]["origins"] == ["independent-reproduction", "published-import"]
    assert cells[89, "skew-sds"]["origins"] == ["participant-result"]
    assert cells[89, "best"]["origins"] == ["published-import"]
    assert "participant-result" not in cells[89, "good"]["origins"]
    assert all(c["id"] != "best-73-campaign" for c in cells[73, "general"]["contributions"])


def test_submitter_is_not_automatically_discoverer(board):
    from verify.contributions import apply

    d, r, _ = deepcopy(board)
    for doc in d.values():
        doc["submitted_by"] = "unrelated-importer"
    apply(d, r)
    assert r["best-n73-campaign"]["contributions"][0]["contributors"][0]["github"] == "vxvware"
    assert all(
        p.get("github") != "unrelated-importer"
        for result in r.values()
        for g in result["contributions"]
        for p in g["contributors"]
    )


@pytest.mark.parametrize("bad_reference", ["seed", "entry", "stratum", "duplicate", "schema"])
def test_invalid_contribution_registry_rejected(board, tmp_path, bad_reference):
    import shutil

    from verify.common import write_json
    from verify.contributions import apply

    shutil.copytree(ROOT / "baselines", tmp_path / "baselines")
    registry = read_json(tmp_path / "baselines/contributions.json")
    first = registry["contributions"][0]
    if bad_reference == "seed":
        first["seed_artifacts"] = ["missing-seed"]
    elif bad_reference == "entry":
        first["entry_ids"] = ["missing-entry"]
    elif bad_reference == "stratum":
        first["stratum"] = "williamson"
    elif bad_reference == "duplicate":
        registry["contributions"].append(deepcopy(first))
    else:
        first["relation"] = "self-certified-discovery"
    write_json(tmp_path / "baselines/contributions.json", registry)
    d, r, _ = deepcopy(board)
    with pytest.raises(ValueError):
        apply(d, r, tmp_path)


def gs_array(rows):
    """Mirror of the block layout drawn by site/picture.js."""
    import numpy as np

    n = len(rows[0])
    circ = lambda x: np.array([[x[(j - i) % n] for j in range(n)] for i in range(n)])  # noqa: E731
    a, b, c, d = (circ(r) for r in rows)
    xr = lambda m: m[:, ::-1]  # noqa: E731
    rx = lambda m: m[::-1, :]  # noqa: E731
    return np.block(
        [
            [a, xr(b), xr(c), xr(d)],
            [-xr(b), a, -rx(d), rx(c)],
            [-xr(c), rx(d), a, -rx(b)],
            [-xr(d), -rx(c), rx(b), a],
        ]
    )


@pytest.mark.parametrize("ident", ["n49-703082c3c1ffa487f376", "n13-02eb7cd20dc9fc9999b6"])
def test_pictured_array_is_hadamard(board, ident):
    import numpy as np

    rows = board[1][ident]["canonical_rows"]
    h = gs_array(rows)
    assert np.array_equal(h @ h.T, 4 * len(rows[0]) * np.eye(len(h), dtype=int))


def test_registered_census_replays_make_published_counts_exact(board):
    _d, r, _b = board
    for n, count, engine in (
        (39, 1, "williamson-census-c-v1"),
        (41, 1, "williamson-census-c-v1"),
        (43, 2, "williamson-census-c-v1"),
        (45, 1, "williamson-compress-v1"),
        (49, 1, "williamson-compress-v1"),
        (51, 2, "williamson-compress-v1"),
        (55, 1, "williamson-compress-v1"),
        (57, 1, "williamson-compress-v1"),
        (63, 2, "williamson-compress-v1"),
        (47, 0, "williamson-census-c-v1"),
        (53, 0, "williamson-hkt-v1"),
        (59, 0, "williamson-hkt-v1"),
        (61, 1, "williamson-hkt-v2"),
        (65, 0, "williamson-compress-v2"),
        (71, 0, "williamson-hkt-v4"),
    ):
        x = r[f"williamson-n{n}"]
        assert (x["bound"], x["tier"], x["count"]) == ("exact", "reproduced", count)
        assert x["claim_kind"] == ("lower-bound" if n in (61, 65, 71) else "published-exact")
        assert "registered-full-census-replay" in x["checks"]
        assert x["replay"]["engine_id"] == engine


def test_registered_census_replay_rejects_tampering(board):
    from verify.census_replays import apply_report
    from verify.common import digest, read_json

    d, r, _b = board
    entry = d["williamson-n43"]
    report = read_json(ROOT / "evidence/census-replays/williamson-n43.json")
    sha = digest(ROOT / "census/williamson-n43.json")
    reps = [r[q]["canonical_rows"] for q in entry["representatives"]]

    def attempt(**changes):
        bad = dict(report, **changes)
        with pytest.raises(ValueError):
            apply_report(entry, dict(r["williamson-n43"]), bad, sha, reps)

    attempt(entry_sha256="0" * 64)
    attempt(engine_sha256={})
    attempt(status="failed")
    attempt(mode="sample")
    attempt(rows=report["rows"][:1])  # one class of two
    attempt(rows=report["rows"] + [report["rows"][0].replace("+", "-", 1)])
    good = dict(r["williamson-n43"])
    apply_report(entry, good, report, sha, reps)
    assert good["bound"] == "exact"


def test_registered_good_replays_make_counts_exact(board):
    _d, r, _b = board
    for ident, count in (
        ("vxvware-good-n45", 4),
        ("good-n47", 0),
        ("good-n49", 0),
        ("good-n51", 0),
        ("vxvware-good-n53", 1),
    ):
        x = r[ident]
        assert (x["bound"], x["tier"], x["count"]) == ("exact", "reproduced", count)
        assert x["replay"]["engine_id"] == "good-census-c-v1"


def test_registered_kkss_v3_replay(board):
    _, r, _ = board
    x = r["vxvware-kkss-n59"]
    assert (x["bound"], x["tier"], x["count"]) == ("exact", "reproduced", 1)
    assert x["replay"]["engine_id"] == "kkss-census-c-v3"


def test_new_results_are_worded_from_the_board(board):
    import importlib.util

    spec = importlib.util.spec_from_file_location("site_build", ROOT / "site/build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    new_results = module.new_results
    d, r, b = board
    rows = new_results(summary(d, r, b), r)
    # The one row that contradicts a published result carries its source and stays among the counts.
    correction = [x for x in rows if x["source"]]
    assert [(x["stratum"], x["n"]) for x in correction] == [("kkss", 49)]
    assert (correction[0]["type"], correction[0]["order"], correction[0]["result"]) == (
        "G-matrices",
        49,
        "exactly 1 class",
    )
    assert "1802.00556" in correction[0]["source"]["url"]
    texts = {x["text"] for x in rows}
    # Williamson 61 was classified in a 2012 paper, Williamson 65 has earlier
    # public records and G-matrices at 53 have no parameter set: none is listed
    # as new.
    assert "Williamson matrices of order 61: exactly 1 class." not in texts
    assert "Williamson matrices of order 65: none." not in texts
    assert "G-matrices of order 53: none." not in texts
    assert "G-matrices of order 57: none." in texts
    assert "G-matrices of order 73: none." in texts
    assert "G-matrices of order 61: exactly 2 classes." in texts
    assert "Best matrices of order 73: none." in texts
    # The board has not replayed the good-67 census; its row keeps the qualifier, which its cell page states.
    by_cell = {(x["n"], x["stratum"]): x for x in summary(*board)["cells"]}
    assert "reproduced" not in by_cell[67, "good"]["empty_basis"]
    qualified = {x["text"]: x["qualifier"] for x in rows if x.get("qualifier")}
    assert qualified == {"Good matrices of order 67: none.": "complete search reported, not rerun here"}
    # Good matrices at 75 were reported in a note of 2026-11-16, before the board's census: not new.
    assert "Good matrices of order 75: none." not in texts
    assert by_cell[75, "good"]["status"] == "empty" and "reproduced" in by_cell[75, "good"]["empty_basis"]
    assert "independent-reproduction" in by_cell[75, "good"]["origins"]
    # The shift-class counts are not claimed as new.
    assert not any("cyclic shifts" in t for t in texts)


def test_filled_baseline_gaps_name_flagged_entries(board):
    gaps = read_json(ROOT / "baselines/skew-gaps.json")
    filled = {x["order"]: x["entry_ids"] for x in gaps["filled_on_board"]}
    assert set(filled) <= set(gaps["orders"])
    assert {356, 476} <= set(filled)
    for order, idents in filled.items():
        assert idents
        for ident in idents:
            flags = board[1][ident]["flags"]
            assert any(f["kind"] == "fills-a-baseline-gap" and f["order"] == order for f in flags)


def test_even_williamson_baseline_records(board):
    _, _, records = board
    even = {rec["n"]: rec for rec in records if rec["n"] % 2 == 0}
    assert all(rec["stratum"] == "williamson" and rec["status"] == "exists" for rec in even.values())
    counted = {n: rec["published_classes"]["count"] for n, rec in even.items() if "published_classes" in rec}
    assert sorted(counted) == list(range(2, 71, 2))
    assert (counted[18], counted[64], counted[70]) == (23, 69960, 98)
    # The total over the even orders up to 70 that the authors state in their later paper.
    assert sum(counted.values()) == 130739
    assert all("E1 to E5" in rec["published_classes"]["equivalence"] for rec in even.values() if rec["n"] <= 70)
    # Above 70 a record needs an existence record at the odd part of n, which 47, 53, 59 and 65 lack.
    assert sorted(set(range(72, 132, 2)) - set(even)) == [94, 106, 118, 130]
    # Past 130 as well, an even n lacks a record exactly when its odd part has no existence record.
    odd = {rec["n"] for rec in records if rec["n"] % 2 and rec["stratum"] == "williamson" and rec["status"] == "exists"}
    assert all((n // (n & -n) in odd) == (n in even) for n in range(72, 301, 2))
    assert len(set(range(2, 301, 2)) - set(even)) == 38


def test_baseline_rules_reach_the_end_of_the_grid(board):
    _, _, records = board
    late = [rec for rec in records if rec["n"] > 131]
    assert max(rec["n"] for rec in late) == 300 and {rec["baseline_date"] for rec in late} == {"2026-11-25"}
    turyn = sorted(rec["n"] for rec in late if rec["n"] % 2 and rec["stratum"] == "williamson")
    assert (
        turyn[:4] == [135, 139, 141, 145]
        and len(turyn) == 29
        and all(
            "Turyn" in rec["source"]["title"] for rec in late if rec["n"] in turyn and rec["stratum"] == "williamson"
        )
    )
    spence = sorted(rec["n"] for rec in late if rec["stratum"] == "kkss" and rec["status"] == "exists")
    assert spence == [135, 139, 147, 159, 175, 187, 195, 199, 211, 231, 255, 271, 279]
    # No good or best record exists past 131: the cited sources give no infinite family of either.
    assert {rec["stratum"] for rec in late} == {"williamson", "kkss"}
