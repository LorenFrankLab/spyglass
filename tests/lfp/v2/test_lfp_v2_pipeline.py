"""Functions that check, run and look up the tables from a notebook.

The recording has known theta and ripple waves, a pulse on every electrode at
60 s and one on electrode 9 only at 70 s. Electrode 11 is marked as bad.
"""

import doctest
import re
from pathlib import Path

import numpy as np
import pytest

RAW_TIMES = "raw data valid times"
DEFAULT = "lowpass_400_1khz"
BANDS = ["theta_5_11", "ripple_150_250"]
# Edge margins at 1 kHz in seconds, found from the coefficients by hand.
MARGIN = {"theta_5_11": 0.553, "ripple_150_250": 0.053}


@pytest.fixture(scope="module")
def pipeline(tables):
    from spyglass.lfp.v2 import pipeline

    return pipeline


@pytest.fixture(scope="module")
def session(tables, waves, add_target):
    """The recording, with LFP electrode groups and target intervals."""
    for group, electrodes in {
        "ca1": [2, 5, 9, 11],
        "good": [2, 5, 9],
        "grown": [2, 5],
    }.items():
        tables.group.create_lfp_electrode_group(waves.name, group, electrodes)
    for name, times in {
        "both pulses": [[55, 75]],
        "quiet": [[62, 69]],
        "past the end": [[70, 100]],
        "outside": [[100, 200]],
        "0.5 s": [[52, 52.5]],
        "1.5 s": [[52, 53.5]],
    }.items():
        add_target(waves.name, name, times)
    tables.params.insert(
        [
            ("aliases at 1 kHz", 400, 700, 1000, 1),
            ("rate out of reach", 400, 500, 6000, 1),
            ("above half the rate", 4000, 5500, 10_000, 1),
        ]
    )
    tables.band_params.insert(
        [
            ("alias at 250", 140, 150, 250, 260, 250, 1),
            ("above half the rate", 300, 350, 480, 520, None, 1),
            ("out of reach", 4, 5, 11, 12, 700, 1),
            ("theta at 250", 4, 5, 11, 12, 250, 1),
        ]
    )
    return waves


@pytest.fixture
def count_rows(tables):
    """Number of rows in every table that a run could write to."""

    def count():
        return {
            table.full_table_name: len(table())
            for table in (
                tables.params,
                tables.selection,
                tables.lfp,
                tables.output,
                tables.output.LFPV2,
                tables.artifact_params,
                tables.artifact_selection,
                tables.artifacts,
                tables.artifacts.Electrode,
                tables.band_group,
                tables.band_group.Electrode,
                tables.band_params,
                tables.band_selection,
                tables.band,
                tables.group,
                tables.intervals,
                tables.files,
            )
        }

    return count


def _settings(
    nwb_file_name,
    lfp_electrode_group_name,
    target_interval_list_name,
    lfp_params_name=DEFAULT,
    artifact_params_name=None,
    bands=None,
):
    """Arguments of a run by name, without those that are None."""
    return {k: v for k, v in locals().items() if v is not None}


def _stage_lines(summary):
    """Status, valid share in percent and requested seconds of each stage."""
    pattern = r"^  (\S+) +(computed|reused) .*valid ([\d.]+)% of ([\d.]+) s"
    return {
        name: (status, float(share), float(requested))
        for name, status, share, requested in re.findall(
            pattern, summary, re.MULTILINE
        )
    }


# ---------------------------------- The run ----------------------------------


@pytest.mark.slow
def test_run_and_repeat(pipeline, tables, session, count_rows):
    """A repeat gives the same ids and adds no row to any table."""
    call = dict(
        nwb_file_name=session.name,
        lfp_electrode_group_name="repeat",
        target_interval_list_name="both pulses",
        artifact_params_name="mad_default",
        bands=BANDS,
        band_electrodes=[5, 2],
        references={2: 9},
    )
    tables.group.create_lfp_electrode_group(
        session.name, "repeat", [2, 5, 9, 11]
    )
    before = count_rows()
    report = pipeline.preflight_lfp_v2(**call)
    assert report
    assert not any(stage.is_stored for stage in report.stages)
    assert count_rows() == before

    first = pipeline.run_lfp_v2(**call)
    after = count_rows()
    added = {k: after[k] - before[k] for k in after if after[k] != before[k]}
    assert added == {
        table.full_table_name: n
        for table, n in (
            (tables.selection, 1),
            (tables.lfp, 1),
            (tables.output, 1),
            (tables.output.LFPV2, 1),
            (tables.artifact_selection, 1),
            (tables.artifacts, 1),
            (tables.artifacts.Electrode, 4),
            (tables.band_group, 1),
            (tables.band_group.Electrode, 2),
            (tables.band_selection, 2),
            (tables.band, 2),
            (tables.intervals, 4),
            (tables.files, 3),
        )
    }
    assert first.computed == {"LFP", "Artifacts", *BANDS}
    assert first.made_band_electrode_group
    assert first.references == {2: 9, 5: None}

    report = pipeline.preflight_lfp_v2(**call)
    assert all(stage.is_stored for stage in report.stages)
    second = pipeline.run_lfp_v2(**call)
    assert count_rows() == after
    assert second.computed == set()
    assert not second.made_band_electrode_group
    for name in ("lfp_key", "lfp_merge_id", "artifact_key", "band_keys"):
        assert getattr(first, name) == getattr(second, name)

    # The keys lead to the results.
    lfp_row = tables.output.LFPV2 & {"merge_id": first.lfp_merge_id}
    assert lfp_row.fetch1("lfp_electrode_group_name") == "repeat"
    assert len(tables.artifacts & first.artifact_key) == 1
    theta = first.band("theta_5_11").fetch1_dataframe()
    expected = session.analytic("theta", 2, 9, theta.index.to_numpy()).real
    error = np.abs(theta[2] - expected)
    assert np.nanmax(error) < 0.1 * np.abs(expected).max()
    with pytest.raises(ValueError, match="no band 'delta'.*theta_5_11"):
        first.band("delta")


def test_reports_true_rates_and_margins(pipeline, session, add_target):
    """The same before and after the run."""
    target = add_target(session.name, "rates", [[52, 58]])
    call = _settings(session.name, "ca1", target, DEFAULT, "none")
    bands = [*BANDS, "theta at 250"]
    before = pipeline.preflight_lfp_v2(**call, bands=bands)
    pipeline.run_lfp_v2(**call, bands=bands)
    after = pipeline.preflight_lfp_v2(**call, bands=bands)
    for report in (before, after):
        stages = {s.stage: s for s in report.stages}
        assert list(stages) == ["LFP", "Artifacts", *bands]
        for name, rate in {
            "LFP": 1000,
            "theta_5_11": 1000,
            "theta at 250": 250,
        }.items():
            assert stages[name].sampling_rate == pytest.approx(rate, abs=1e-6)
        for name in BANDS:
            assert stages[name].margin_s == pytest.approx(MARGIN[name])
        text = report.summary()
        assert re.search(r"theta at 250 .* 250\.00 Hz +margin 0\.553 s", text)
        assert text.endswith("Ready to run")
    assert "to make" in before.summary() and "stored" not in before.summary()
    assert "stored" in after.summary() and "to make" not in after.summary()


def test_lfp_only(pipeline, session, add_target):
    target = add_target(session.name, "only an lfp", [[62, 69]])
    run = pipeline.run_lfp_v2(session.name, "good", target)
    assert run.computed == {"LFP"}
    assert run.artifact_key is None and run.band_keys == {}
    assert run.references == {}
    assert run.lfp().fetch1("KEY") == run.lfp_key
    lfp = run.lfp().fetch1_dataframe()
    assert list(lfp.columns) == [2, 5, 9]
    text = run.summary()
    assert "LFP electrodes: 2, 5, 9" in text
    assert str(run.lfp_merge_id) in text
    assert "ripple detection" not in text


def test_example_in_the_docstring(pipeline, session, monkeypatch):
    """It runs as written, with no other imports."""
    import matplotlib.pyplot as plt

    plt.close("all")
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    example = doctest.DocTestParser().get_doctest(
        pipeline.__doc__, {"nwb_file_name": session.name}, "example", None, 0
    )
    outputs = []

    class KeepOutput(doctest.OutputChecker):
        def check_output(self, want, got, optionflags):
            outputs.append(got)
            return True

    runner = doctest.DocTestRunner(KeepOutput(), verbose=False)
    assert runner.run(example, clear_globs=False).failed == 0
    printed, names = "".join(outputs), example.globs
    assert "Ready to run" in printed
    assert "Band electrodes: 2, 5 minus 9; 9, 11 without reference" in printed
    for frame in ("lfp", "theta"):
        assert list(names[frame].columns) == [2, 5, 9, 11]
        assert names[frame].attrs["unit"] == "uV"
    assert len(plt.get_fignums()) == 1
    plt.close("all")


# --------------------------------- Preflight ---------------------------------


def test_raw_file_that_is_not_on_this_computer(
    pipeline, common, session, add_target, only_remote
):
    """New files copy from it, but stored results do not need it."""
    target = add_target(session.name, "remote raw", [[62, 65]])
    call = _settings(session.name, "good", target, DEFAULT, "none")
    pipeline.run_lfp_v2(**call)
    only_remote(common.Nwbfile.get_abs_path(session.name))
    assert pipeline.preflight_lfp_v2(**call)
    for changed in (
        {**call, "bands": "ripple_150_250"},
        {**call, "lfp_params_name": "v1_400_425_1khz"},
    ):
        (problem,) = pipeline.preflight_lfp_v2(**changed).errors
        assert "raw file is not on this computer" in problem
    # Finding artifacts makes no file.
    changed = {**call, "artifact_params_name": "mad_default"}
    assert pipeline.preflight_lfp_v2(**changed)


def test_raw_file_that_is_nowhere(
    pipeline, common, session, add_target, move_away
):
    target = add_target(session.name, "no raw", [[62, 65]])
    path = common.Nwbfile.get_abs_path(session.name)
    move_away(path)
    report = pipeline.preflight_lfp_v2(
        session.name, "ca1", target, bands="delta", artifact_params_name="none"
    )
    missing_band, missing_file = report.errors
    assert "no parameters named 'delta'" in missing_band
    assert "raw file is not on this computer" in missing_file
    assert path in missing_file


def test_stored_lfp_whose_file_is_nowhere(
    pipeline, common, session, add_target, move_away
):
    target = add_target(session.name, "no lfp file", [[62, 65]])
    run = pipeline.run_lfp_v2(session.name, "good", target)
    name = run.lfp().fetch1("analysis_file_name")
    move_away(common.AnalysisNwbfile.get_abs_path(name, from_schema=True))
    (problem,) = pipeline.preflight_lfp_v2(session.name, "good", target).errors
    assert problem.startswith("LFP: ") and name in problem
    assert f"(LFPV2 & {run.lfp_key}).delete()" in problem


def test_damaged_file(pipeline, common, session, add_target, move_away):
    """Such as a raw file that was only copied in part."""
    target = add_target(session.name, "damaged raw", [[62, 65]])
    path = Path(common.Nwbfile.get_abs_path(session.name))
    put_back = move_away(path)
    path.write_bytes(Path(f"{path}.moved").read_bytes()[:100_000])
    (problem,) = pipeline.preflight_lfp_v2(session.name, "ca1", target).errors
    assert problem.startswith(f"LFP: {path} cannot be read: ")
    assert "complete copy" in problem
    path.unlink()
    put_back()


def test_linked_raw_file_that_comes_back(
    pipeline, common, session, add_target, move_away
):
    """The file in ``Nwbfile`` links to the original, which holds the data."""
    target = add_target(session.name, "no original", [[62, 65]])
    path = common.Nwbfile.get_abs_path(session.name)
    put_back = move_away(path.replace("_.nwb", ".nwb"))
    (problem,) = pipeline.preflight_lfp_v2(session.name, "ca1", target).errors
    assert path in problem and "linked file" in problem
    put_back()
    assert pipeline.preflight_lfp_v2(session.name, "ca1", target)


def test_preflight_reads_no_signal(pipeline, session, signal_reads, add_target):
    target = add_target(session.name, "unread", [[51, 79]])
    call = _settings(
        session.name, "good", target, DEFAULT, "mad_default", BANDS
    )
    report = pipeline.preflight_lfp_v2(**call)
    assert report and not report.stages[0].is_stored
    assert signal_reads == []


def test_preflight_lists_every_problem(pipeline, session, count_rows):
    before = count_rows()
    call = dict(
        nwb_file_name=session.name,
        lfp_electrode_group_name="ca1",
        target_interval_list_name="missing",
        lfp_params_name="lowpass",
        bands=["delta", "theta_5_11"],
        band_electrodes=[2, 9],
        references={2: 11, 9: 9},
    )
    report = pipeline.preflight_lfp_v2(**call)
    assert not report
    expected = [
        ("LFP: LFPParams has no parameters named 'lowpass'", "insert_default"),
        ("delta: LFPBandParams has no parameters", "Choose one of"),
        ("Artifacts: artifact_params_name is needed", "'mad_default'"),
        ("LFP: the interval list 'missing' does not", "Choose one of ['"),
        ("Band electrodes: electrodes [9] are their own", "Leave them out"),
        ("Band electrodes: reference electrodes [11]", "Choose other"),
    ]
    assert len(report.errors) == len(expected)
    text = report.summary()
    for (problem, fix), found in zip(expected, report.errors):
        assert found.startswith(problem) and fix in found
        assert found in text
    assert "Ready" not in text

    with pytest.raises(ValueError) as error:
        pipeline.run_lfp_v2(**call)
    assert str(error.value) == text
    assert count_rows() == before


def test_shipped_params_that_were_not_inserted(
    pipeline, tables, session, monkeypatch
):
    """One instruction for every table, which is enough."""
    for table, row in (
        (tables.params, ("new lfp", 400, 500, 1000, 1)),
        (tables.artifact_params, ("new none", "none", {})),
        (tables.band_params, ("new ripple", 140, 150, 250, 260, None, 1)),
    ):
        monkeypatch.setattr(table, "_default_rows", [row])
    call = dict(
        nwb_file_name=session.name,
        lfp_electrode_group_name="good",
        target_interval_list_name="quiet",
        lfp_params_name="new lfp",
        bands=["new ripple", "ripple_150_250"],
    )
    problem, _ = pipeline.preflight_lfp_v2(**call).errors
    assert "'new lfp', 'new ripple'" in problem
    call["artifact_params_name"] = "new none"
    (problem,) = pipeline.preflight_lfp_v2(**call).errors
    assert "'new lfp', 'new none', 'new ripple'" in problem
    assert "initialize_lfp_v2_defaults()" in problem
    pipeline.initialize_lfp_v2_defaults()
    assert pipeline.preflight_lfp_v2(**call)


def test_names_to_choose_from(pipeline, tables, ingest_recording):
    """What a new user needs next is in the message."""
    wave = np.sin(np.arange(20_000) / 200)[:, None] * [1, 2]
    name = ingest_recording("lfpv2names", wave, [2, 5], rate=10_000.0)
    call = (name, "ca1", "sleep")
    no_group, no_target = pipeline.preflight_lfp_v2(*call).errors
    assert "'ca1' does not exist" in no_group
    assert "has no LFP electrode groups yet. Make it with" in no_group
    assert (
        "LFPElectrodeGroup.create_lfp_electrode_group("
        f"nwb_file_name='{name}', group_name='ca1', "
        "electrode_list=[...])"
    ) in no_group
    assert no_target.endswith(f"Choose one of ['{RAW_TIMES}']")
    tables.group.create_lfp_electrode_group(
        nwb_file_name=name, group_name="ca1", electrode_list=[2, 5]
    )
    (problem,) = pipeline.preflight_lfp_v2(*call[:1], "ca2", RAW_TIMES).errors
    assert "which has ['ca1']. Choose one of those, or make it" in problem

    # Names that a pipeline made come last, whatever their first letter.
    made_by = {**{f"a_{i}": "lfp_v2" for i in range(30)}, "z": ""}
    tables.intervals.insert(
        [
            {
                "nwb_file_name": name,
                "interval_list_name": interval,
                "valid_times": np.array([[1, 2]]),
                "pipeline": pipeline_name,
            }
            for interval, pipeline_name in made_by.items()
        ]
    )
    (problem,) = pipeline.preflight_lfp_v2(*call).errors
    assert f"['{RAW_TIMES}', 'z', 'a_0'," in problem
    assert problem.endswith("] or the 12 others in IntervalList")


@pytest.mark.parametrize(
    "wrong", [dict(bands=[(5, 11)]), dict(lfp_params_name={"pass_hz": 400})]
)
def test_values_instead_of_names(pipeline, session, wrong):
    with pytest.raises(TypeError, match="names of stored parameters, not"):
        pipeline.preflight_lfp_v2(session.name, "ca1", "quiet", **wrong)


def test_band_above_the_lfp(pipeline, tables, session):
    """The LFP keeps up to 400 Hz."""
    tables.band_params.insert(
        [
            ("just above", 340, 350, 401, 411, None, 1),
            ("up to 400", 340, 350, 400, 410, None, 1),
        ]
    )
    report = pipeline.preflight_lfp_v2(
        session.name,
        "good",
        "quiet",
        artifact_params_name="mad_default",
        bands=["up to 400", "just above"],
    )
    (warning,) = report.warnings
    assert warning.startswith("just above: the LFP filter")


def test_artifact_params_have_to_be_chosen(pipeline, session):
    with pytest.raises(ValueError, match="needed to make bands") as error:
        pipeline.run_lfp_v2(session.name, "ca1", "quiet", bands=BANDS)
    for name in ("none", "mad_default"):
        assert f"'{name}'" in str(error.value)


GOOD = dict(
    group="good",
    target="quiet",
    lfp_params_name=DEFAULT,
    artifacts="none",
    band="ripple_150_250",
    electrodes=[2, 5],
    references={2: 9},
)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({}, None),
        (dict(target=RAW_TIMES, artifacts="mad_default"), None),
        (dict(target="past the end"), None),
        (dict(electrodes=[2, 5, 9], references=None), None),
        (dict(group="ca1", electrodes=[11]), "references has electrodes"),
        (dict(group="ca1", electrodes=[11], references=None), None),
        (dict(target="1.5 s"), None),
        (dict(session="none_.nwb"), "insert_sessions"),
        (dict(group="none"), "create_lfp_electrode_group"),
        (dict(target="none"), "'none' does not exist in this session"),
        (dict(target="outside"), "no valid raw data"),
        (dict(lfp_params_name="none"), "LFPParams has no parameters"),
        (dict(lfp_params_name="aliases at 1 kHz"), "alias into the passband"),
        (dict(lfp_params_name="rate out of reach"), "Cannot reach 6000"),
        (dict(lfp_params_name="above half the rate"), "must be below half"),
        (dict(artifacts="mad"), "LFPArtifactParams has no parameters"),
        (dict(band="theta"), "LFPBandParams has no parameters"),
        (dict(band="alias at 250"), "alias into the passband"),
        (dict(band="above half the rate"), "alias|must be below half"),
        (dict(band="out of reach"), "Cannot reach 700"),
        (dict(electrodes=[2, 11]), r"\[11\] are not in the LFP electrode"),
        (dict(electrodes=[]), "no electrodes were given"),
        (dict(electrodes=5), "Band electrodes: electrodes must be a list"),
        (dict(electrodes="ca1"), "Band electrodes: electrodes must be a list"),
        (dict(references={2: [9]}), "dictionary of electrode to reference"),
        (dict(references={2: 99}), r"\[99\] are not in the LFP electrode"),
        (dict(references={2: 2}), "their own reference"),
        (dict(references={9: 2}), "references has electrodes"),
        (dict(references=[9, 9]), "dictionary of electrode to reference"),
        (dict(group="ca1", references={2: 11}), "marked as bad"),
    ],
)
def test_preflight_agrees_with_the_tables(
    pipeline, tables, session, detect_in, populate_band, changes, message
):
    """It accepts what the tables accept, and refuses what they refuse."""
    call = {"session": session.name, **GOOD, **changes}

    def check():
        report = pipeline.preflight_lfp_v2(
            call["session"],
            call["group"],
            call["target"],
            lfp_params_name=call["lfp_params_name"],
            artifact_params_name=call["artifacts"],
            bands=[call["band"]],
            band_electrodes=call["electrodes"],
            references=call["references"],
        )
        if message is None:
            assert report.errors == []
        else:
            assert re.search(message, "\n".join(report.errors))
        return bool(report)

    def make():
        session_key = {"nwb_file_name": call["session"]}
        target = {"target_interval_list_name": call["target"]}
        group = {"lfp_electrode_group_name": call["group"]}
        lfp_key = tables.selection.insert_selection(
            {
                **session_key,
                **group,
                **target,
                "lfp_params_name": call["lfp_params_name"],
            }
        )
        tables.lfp.populate(lfp_key)
        merge_id = (tables.output.LFPV2 & lfp_key).fetch1("merge_id")
        artifact_key = detect_in(call["session"], merge_id, call["artifacts"])
        name = f"{call['electrodes']} {call['references']}"
        band_group = tables.band_group.create_group(
            call["session"],
            call["group"],
            name,
            call["electrodes"],
            call["references"],
        )
        populate_band(
            {
                **artifact_key,
                **band_group,
                **target,
                "lfp_band_params_name": call["band"],
            }
        )

    accepted = check()
    assert accepted == (message is None)
    if accepted:
        make()
    else:
        with pytest.raises(ValueError):
            make()
    # The same answer when some or all of the results are stored.
    assert check() == accepted


@pytest.mark.parametrize("target", ["outside", "missing"])
def test_bands_are_checked_without_times(pipeline, session, target):
    """A target that cannot be used does not hide a problem of a band."""
    report = pipeline.preflight_lfp_v2(
        session.name,
        "ca1",
        target,
        artifact_params_name="none",
        bands=["alias at 250", *BANDS],
    )
    of_lfp, of_band = report.errors
    assert of_lfp.startswith("LFP: ")
    assert of_band.startswith("alias at 250: At 250")
    rates = {s.stage: s.sampling_rate for s in report.stages}
    assert rates["LFP"] == pytest.approx(1000)
    assert rates["theta_5_11"] == pytest.approx(1000)
    assert rates["alias at 250"] is None


@pytest.mark.parametrize(
    "target, stage, kept",
    [("0.5 s", "LFP", "none"), ("1.5 s", "theta_5_11", "LFP, Artifacts")],
)
def test_target_too_short_for_the_margins(
    pipeline, session, target, stage, kept
):
    """Only the run finds this, and keeps what it made before."""
    call = _settings(
        session.name, "good", target, DEFAULT, "none", "theta_5_11"
    )
    report = pipeline.preflight_lfp_v2(**call)
    assert report
    assert re.search(r"theta_5_11 .*margin 0\.553 s", report.summary())
    with pytest.raises(RuntimeError, match=f"at the stage '{stage}'") as error:
        pipeline.run_lfp_v2(**call)
    text = str(error.value)
    assert "No valid times are left after dropping stretches" in text
    assert "Choose a longer target interval" in text
    assert f"Finished stages were kept: {kept}" in text


def test_preflight_sees_a_changed_electrode_group(pipeline, tables, session):
    call = (session.name, "grown", "quiet")
    pipeline.run_lfp_v2(*call)
    tables.group.create_lfp_electrode_group(
        session.name, "grown", [2, 5, 9], skip_duplicates=True
    )
    report = pipeline.preflight_lfp_v2(*call)
    (problem,) = report.errors
    assert "changed after its LFP was made" in problem


def test_preflight_sees_a_leftover_entry(pipeline, tables, session, add_target):
    """It would stop the run after the LFP was computed."""
    target = add_target(session.name, "leftover", [[62, 65]])
    call = (session.name, "good", target)
    first = pipeline.run_lfp_v2(*call)
    entry = {"merge_id": first.lfp_merge_id}
    (tables.output.LFPV2 & entry).delete_quick()
    first.lfp().delete_quick()
    (problem,) = pipeline.preflight_lfp_v2(*call).errors
    command = f"(LFPOutput & {{'merge_id': '{first.lfp_merge_id}'}})"
    assert problem.startswith("LFP: ") and command in problem
    (tables.output & entry).super_delete(warn=False, safemode=False)
    assert pipeline.run_lfp_v2(*call).lfp_merge_id == first.lfp_merge_id


@pytest.fixture(scope="module")
def with_gap(tables, ingest_recording):
    """A recording from 0 to 4 s and from 5 to 9 s."""
    times = np.r_[0:40_000, 50_000:90_000] / 10_000
    wave = 100 * np.sin(2 * np.pi * 8 * times)[:, None]
    name = ingest_recording("lfpv2gap", wave, [3], timestamps=times)
    tables.group.create_lfp_electrode_group(name, "all", [3])
    return name


def test_raw_times_that_someone_changed(pipeline, tables, ingest_recording):
    """The checks of the raw file, and valid times that end inside it."""
    times = np.arange(50_000) / 10_000
    wave = 100 * np.sin(2 * np.pi * 8 * times)[:, None]
    name = ingest_recording(
        "lfpv2late", wave, [3], rate=10_000.0, starting_time=100.0
    )
    tables.group.create_lfp_electrode_group(name, "all", [3])
    call = (name, "all", RAW_TIMES)
    (problem,) = pipeline.preflight_lfp_v2(*call).errors
    assert "Set the valid_times" in problem
    tables.intervals.update1(
        {
            "nwb_file_name": name,
            "interval_list_name": RAW_TIMES,
            "valid_times": np.array([[101.0, 102.5], [103.0, 104.5]]),
        }
    )
    run = pipeline.run_lfp_v2(*call)
    valid = _stage_lines(run.summary())["LFP"]
    assert valid == ("computed", 100.0, 3.0)


def test_names_in_another_case(
    pipeline, tables, session, add_target, count_rows
):
    """MySQL takes them for the stored names. So do the ids and the keys."""
    tables.group.create_lfp_electrode_group(session.name, "cased", [2, 5, 9])
    call = dict(
        nwb_file_name=session.name,
        lfp_electrode_group_name="cased",
        target_interval_list_name=add_target(session.name, "Sleep", [[62, 68]]),
        lfp_params_name=DEFAULT,
        artifact_params_name="mad_default",
        band_electrode_group_name="Mine",
    )
    other = {name: value.swapcase() for name, value in call.items()}
    first = pipeline.run_lfp_v2(
        **{**other, "band_electrode_group_name": "Mine"},
        bands=["Ripple_150_250", "RIPPLE_150_250"],
        band_electrodes=[2],
    )
    assert first.lfp_key == {
        "nwb_file_name": session.name,
        "lfp_electrode_group_name": "cased",
        "target_interval_list_name": "Sleep",
        "lfp_params_name": DEFAULT,
    }
    assert len(first.band("Ripple_150_250")) == 1
    before = count_rows()
    for names in (call, other):
        again = pipeline.run_lfp_v2(**names, bands="ripple_150_250")
        assert again.computed == set()
        for name in ("lfp_key", "lfp_merge_id", "artifact_key", "band_keys"):
            assert getattr(again, name) == getattr(first, name)
        (problem,) = pipeline.preflight_lfp_v2(
            **names, bands="ripple_150_250", band_electrodes=[5]
        ).errors
        assert "already used" in problem
    assert count_rows() == before
    (key,) = first.band_keys.values()
    assert key["lfp_band_params_name"] == "ripple_150_250"
    assert key["lfp_band_electrode_group_name"] == "Mine"


def test_row_inserted_by_hand_in_another_case(
    pipeline, tables, session, add_target
):
    """Its spelling is part of the merge id, so it is kept."""
    target = add_target(session.name, "by hand", [[62, 68]])
    key = {
        "nwb_file_name": session.name,
        "lfp_electrode_group_name": "GOOD",
        "target_interval_list_name": target,
        "lfp_params_name": DEFAULT,
    }
    tables.selection.insert1(key)
    tables.lfp.populate(key)
    call = _settings(
        session.name, "good", target, DEFAULT, "none", "ripple_150_250"
    )
    run = pipeline.run_lfp_v2(**call)
    assert run.lfp_key == key
    assert run.computed == {"Artifacts", "ripple_150_250"}
    assert pipeline.run_lfp_v2(**call).computed == set()
    found = pipeline.find_lfp_results(session.name)
    found = found[found.target_interval_list_name == target]
    assert list(found.electrodes) == [[2, 5, 9], [2, 5, 9]]


@pytest.fixture
def stored_call(pipeline, common, session, add_target, move_away):
    """Arguments of a run that was made before its raw file was archived."""
    target = add_target(session.name, "edited", [[62, 66]])
    call = _settings(session.name, "good", target, DEFAULT, "none")
    pipeline.run_lfp_v2(**call, bands="ripple_150_250")
    move_away(common.Nwbfile.get_abs_path(session.name))
    return call


@pytest.mark.parametrize(
    "edited, times",
    [
        ("target", [[62, 65]]),  # shorter
        ("target", [[62, 69]]),  # longer
        ("target", [[52, 58]]),  # no time in common
        (RAW_TIMES, [[50, 64], [70, 80]]),
    ],
)
def test_times_that_changed_after_the_lfp_was_made(
    pipeline, tables, session, count_rows, stored_call, edited, times
):
    """Seen without the raw file, and before a new band or a reused one."""
    key = {"nwb_file_name": session.name, "interval_list_name": edited}
    if edited == "target":
        key["interval_list_name"] = "edited"
    before = count_rows()
    old = (tables.intervals & key).fetch1("valid_times")
    tables.intervals.update1({**key, "valid_times": np.array(times)})
    try:
        for band in ("ripple_150_250", "theta_5_11"):
            report = pipeline.preflight_lfp_v2(**stored_call, bands=band)
            problem, *others = report.errors
            # Only the band that is not stored yet needs the raw file.
            assert ["raw file" in other for other in others] == (
                [True] if band == "theta_5_11" else []
            )
            assert problem.startswith("LFP: the target interval 'edited'")
            assert "changed after this LFP was made" in problem
            assert "new name" in problem and ").delete()" in problem
            with pytest.raises(ValueError, match="Fix before running"):
                pipeline.run_lfp_v2(**stored_call, bands=band)
    finally:
        tables.intervals.update1({**key, "valid_times": old})
    assert count_rows() == before
    assert (
        pipeline.run_lfp_v2(**stored_call, bands="ripple_150_250").computed
        == set()
    )


def test_times_that_changed_after_a_band_was_made(
    pipeline, tables, session, add_target, populate_band
):
    """The LFP still fits the interval, but the band was made from an edit."""
    target = add_target(session.name, "edited for a band", [[62, 66]])
    call = _settings(session.name, "good", target, DEFAULT, "none")
    run = pipeline.run_lfp_v2(**call, bands="ripple_150_250")
    interval = {"nwb_file_name": session.name, "interval_list_name": target}
    tables.intervals.update1({**interval, "valid_times": np.array([[62, 65]])})
    populate_band(
        {
            **run.band_keys["ripple_150_250"],
            "lfp_band_params_name": "theta_5_11",
        }
    )
    tables.intervals.update1({**interval, "valid_times": np.array([[62, 66]])})
    assert pipeline.preflight_lfp_v2(**call, bands="ripple_150_250")
    (problem,) = pipeline.preflight_lfp_v2(**call, bands=BANDS).errors
    assert problem.startswith("theta_5_11: the target interval")
    assert "changed after this band was made" in problem


def test_references_that_changed_after_a_band_was_made(
    pipeline, tables, session, add_target
):
    """The call fits the group as it is now, but not the stored band."""
    target = add_target(session.name, "new references", [[62, 66]])
    call = dict(
        nwb_file_name=session.name,
        lfp_electrode_group_name="good",
        target_interval_list_name=target,
        artifact_params_name="none",
        bands=["ripple_150_250"],
        band_electrodes=[2],
        band_electrode_group_name="edited",
    )
    pipeline.run_lfp_v2(**call, references={2: 5})
    member = tables.band_group.Electrode & {
        "nwb_file_name": session.name,
        "lfp_band_electrode_group_name": "edited",
    }
    tables.band_group.Electrode.update1(
        {**member.fetch1(), "reference_electrode_id": 9}
    )
    (problem,) = pipeline.preflight_lfp_v2(**call, references={2: 9}).errors
    assert problem.startswith("ripple_150_250: the band electrode group")
    with pytest.raises(ValueError, match="{2: 5} then, {2: 9} now"):
        pipeline.run_lfp_v2(**call, references={2: 9})


def test_bands_settings_need_bands(pipeline, session):
    for extra in (
        dict(references={2: 9}),
        dict(band_electrodes=[2]),
        dict(band_electrode_group_name="x"),
    ):
        report = pipeline.preflight_lfp_v2(
            session.name, "good", "quiet", **extra
        )
        (problem,) = report.errors
        assert "only used for bands" in problem


# ------------------------------- Band electrodes -------------------------------


def test_choice_of_the_band_electrode_group(pipeline, tables, session):
    group = "to choose from"
    tables.group.create_lfp_electrode_group(session.name, group, [2, 5, 9])

    def choose(electrodes=None, references=None, name=None):
        report = pipeline.preflight_lfp_v2(
            session.name,
            group,
            "quiet",
            artifact_params_name="none",
            bands="ripple_150_250",
            band_electrodes=electrodes,
            references=references,
            band_electrode_group_name=name,
        )
        if not report:
            return report.errors
        return (
            report.band_electrode_group_name,
            report.makes_band_electrode_group,
            report.references,
        )

    def make(name, *args):
        tables.band_group.create_group(session.name, group, name, *args)

    everything = {2: None, 5: None, 9: None}
    assert choose() == ("electrodes_1", True, everything)
    make("electrodes_1", [2, 5, 9])
    assert choose() == ("electrodes_1", False, everything)
    assert choose([9, 5, 2]) == ("electrodes_1", False, everything)
    # Other references are another group.
    pair = {2: 9, 5: None}
    assert choose([2, 5], {2: 9}) == ("electrodes_2", True, pair)
    make("by hand", [2, 5], {2: 9})
    assert choose([2, 5], {2: 9}) == ("by hand", False, pair)
    assert choose([2, 5], {2: 9, 5: 9})[0] == "electrodes_2"
    # A name on its own is that group, and otherwise names the electrodes.
    assert choose(name="by hand") == ("by hand", False, pair)
    assert choose([2], name="mine") == ("mine", True, {2: None})
    (problem,) = choose([2], name="by hand")
    assert "already used" in problem and "new name" in problem
    (problem,) = choose([2], name="x" * 65)
    assert "65 characters" in problem and "at most 64" in problem
    (problem,) = choose(name="typo")
    assert "no band electrode group 'typo'" in problem
    assert "'by hand'" in problem


# ---------------------------------- Summary ----------------------------------


def _valid_by_hand(times, artifacts, margin, ends=None):
    """Seconds between valid 1 ms samples, decided sample by sample."""
    distance = np.min(
        [np.maximum(a - times, times - b) for a, b in artifacts], axis=0
    )
    is_valid = distance > margin + 1e-4
    if ends is not None:
        is_valid &= (times > ends[0] - 1e-4) & (times < ends[1] + 1e-4)
    edges = np.flatnonzero(np.diff(np.r_[False, is_valid, False]))
    return np.sum((edges[1::2] - edges[::2] - 1) / 1000)


def test_numbers_in_the_summary(pipeline, tables, session):
    tables.group.create_lfp_electrode_group(session.name, "numbers", [2, 5, 9])
    run = pipeline.run_lfp_v2(
        session.name,
        "numbers",
        "both pulses",
        artifact_params_name="mad half",
        bands=BANDS,
        band_electrodes=[2, 5, 9],
        references={2: 5},
    )
    text = run.summary()
    artifacts = (tables.artifacts & run.artifact_key).fetch1("artifact_times")
    assert len(artifacts) == 1  # the pulse on every electrode
    np.testing.assert_allclose(artifacts, [[60, 60.02]], atol=0.06)

    times = 55 + np.arange(20_001) / 1000
    seconds = {
        "LFP": 20.0,
        "Artifacts": _valid_by_hand(times, artifacts, 0),
        **{
            band: _valid_by_hand(
                times, artifacts, margin, (55 + margin, 75 - margin)
            )
            for band, margin in MARGIN.items()
        },
    }
    lines = _stage_lines(text)
    assert list(lines) == list(seconds)
    for stage, (status, share, requested) in lines.items():
        assert status == "computed"
        assert requested == 20.0
        assert share == pytest.approx(100 * seconds[stage] / 20, abs=0.051)
    assert text.splitlines()[0] == (
        f"LFP v2: {session.name} / numbers / both pulses"
    )
    assert re.search(rf"LFP .* 1000\.00 Hz .*{DEFAULT}", text)
    assert re.search("Artifacts .* 1 found .*mad half", text)
    assert re.search(r"theta_5_11 .* 1000\.00 Hz .*margin 0\.553 s", text)
    assert "2 minus 5; 5, 9 without reference" in text
    name = run.band_keys["theta_5_11"]["lfp_band_electrode_group_name"]
    assert f"(group '{name}', new)" in text
    assert f"LFP merge id: {run.lfp_merge_id}" in text
    assert "no data" not in text
    assert "cannot be used for ripple detection yet" in text


def test_artifact_that_lasts_longer_on_the_reference(v2, pipeline):
    """It is the one that all electrodes have, not another."""
    found = v2.artifacts.ArtifactTimes(
        group=np.array([[1.0, 2.0]]), by_electrode={9: np.array([[0.9, 2.1]])}
    )
    assert pipeline._count_on_references(found, {2: 9}) == {}


def test_requested_time_without_data(pipeline, session):
    """It counts in the share, and is a warning before and after the run."""
    call = (session.name, "good", "past the end")
    report = pipeline.preflight_lfp_v2(*call)
    run = pipeline.run_lfp_v2(*call)
    assert run.warnings == report.warnings
    text = run.summary()
    # 10 s, less 5.4 ms at the end of the recording.
    _, share, requested = _stage_lines(text)["LFP"]
    assert (share, requested) == (33.3, 30.0)
    assert "no data for 20.0 of the 30.0 s requested (66.7%)" in text


def test_requested_time_in_a_gap(pipeline, with_gap, add_target):
    target = add_target(with_gap, "across the gap", [[1, 8]])
    text = pipeline.run_lfp_v2(with_gap, "all", target).summary()
    assert "no data for 1.0 of the 7.0 s requested (14.3%)" in text


@pytest.mark.parametrize(
    "artifacts, references, found, on_references",
    [
        ("mad half", {2: 9}, "1 found", "reference 9 (1)"),
        ("mad half", {2: 9, 9: 5}, "1 found", "reference 9 (1)"),
        ("mad half", {2: 5}, "1 found", None),
        ("mad_default", {2: 9}, "2 found", None),  # both are in the 2
        ("none", {2: 9}, "not searched", None),
    ],
)
def test_artifacts_in_the_summary(
    pipeline, session, artifacts, references, found, on_references
):
    """Those that only a reference has are removed, but not in "found"."""
    text = pipeline.run_lfp_v2(
        session.name,
        "good",
        "both pulses",
        artifact_params_name=artifacts,
        bands="ripple_150_250",
        references=references,
    ).summary()
    assert re.search(rf"^  Artifacts +\w+  +{found}  +valid ", text, re.M)
    lines = [line for line in text.splitlines() if "also removed" in line]
    assert lines == (
        [f"  Artifacts on {on_references} were also removed from the bands"]
        if on_references
        else []
    )


@pytest.mark.parametrize(
    "group, artifacts, references, expected",
    [
        ("good", "mad_default", None, []),
        ("good", "none", None, ["not searched for"]),
        (
            "ca1",
            "mad_default",
            {2: 9},
            ["marked as bad are in the LFP: 11, and in the bands: 11"],
        ),
    ],
)
def test_warnings(pipeline, session, group, artifacts, references, expected):
    call = dict(
        nwb_file_name=session.name,
        lfp_electrode_group_name=group,
        target_interval_list_name="both pulses",
        artifact_params_name=artifacts,
        bands=BANDS,
        references=references,
    )
    report = pipeline.preflight_lfp_v2(**call)
    run = pipeline.run_lfp_v2(**call)
    assert len(run.warnings) == len(expected)
    for pattern, warning in zip(expected, run.warnings):
        assert re.search(pattern, warning)
        assert f"    - {warning}" in run.summary()
    assert report.warnings == run.warnings
    assert ("Warnings" in run.summary()) == bool(expected)


def test_run_logs_its_warnings(pipeline, session, monkeypatch):
    """Also when it reuses everything."""
    logged = []
    monkeypatch.setattr(pipeline.logger, "warning", logged.append)
    for _ in range(2):
        logged.clear()
        run = pipeline.run_lfp_v2(session.name, "ca1", "past the end")
        assert len(run.warnings) == 3
        assert logged == [f"run_lfp_v2: {w}" for w in run.warnings]


def test_run_logs_what_it_computes(pipeline, session, monkeypatch, add_target):
    """A long run shows where it is, and a repeat has nothing to show."""
    target = add_target(session.name, "logged", [[62, 65]])
    call = _settings(session.name, "good", target, DEFAULT, "none")
    logged = []
    monkeypatch.setattr(pipeline.logger, "info", logged.append)
    pipeline.run_lfp_v2(**call)
    own = [line for line in logged if line.startswith("run_lfp_v2: ")]
    assert [re.sub(r"[\d.]+ s$", "", line) for line in own] == [
        f"run_lfp_v2: {stage} {text}"
        for stage in ("LFP", "Artifacts")
        for text in ("computing...", "computed in ")
    ]
    logged.clear()
    pipeline.run_lfp_v2(**call)
    assert not any(line.startswith("run_lfp_v2: ") for line in logged)


def test_warnings_without_bands(pipeline, session):
    run = pipeline.run_lfp_v2(session.name, "ca1", "quiet")
    unchecked, bad = run.warnings
    assert "not searched for" in unchecked
    assert bad == "electrodes marked as bad are in the LFP: 11"
    run = pipeline.run_lfp_v2(
        session.name,
        "ca1",
        "quiet",
        artifact_params_name="mad_default",
        bands=BANDS,
        band_electrodes=[2, 5],
    )
    assert run.warnings == [bad]


def _left_in(run):
    """Electrodes and numbers of artifacts that the summary says are left."""
    found = re.findall(
        r"too few electrodes to be removed: (.*?)\.", run.summary()
    )
    assert len(found) <= 1
    return found[0] if found else None


@pytest.mark.parametrize(
    "electrodes, references, expected",
    [
        ([2, 5], None, None),
        ([2, 9], None, "9 (1)"),
        ([2, 9], {2: 9}, None),  # removed with the reference
    ],
)
def test_artifacts_left_in_the_bands(
    pipeline, session, electrodes, references, expected
):
    """Counted for the electrodes of the bands. They are no warning."""
    run = pipeline.run_lfp_v2(
        session.name,
        "good",
        "both pulses",
        artifact_params_name="mad half",
        bands=BANDS,
        band_electrodes=electrodes,
        references=references,
    )
    assert _left_in(run) == expected
    assert run.warnings == []
    if expected:
        assert "plot_example(9, left_in=True)" in run.summary()


@pytest.mark.parametrize(
    "stop, expected",
    [
        (69.5, None),  # before the pulse
        (70.2, "9 (1)"),  # in the margin of theta, but valid for ripple
    ],
)
def test_artifacts_left_near_the_end_of_the_target(
    pipeline, session, add_target, stop, expected
):
    target = add_target(session.name, f"62 to {stop} s", [[62, stop]])
    run = pipeline.run_lfp_v2(
        **_settings(session.name, "good", target, DEFAULT, "mad half", BANDS)
    )
    assert _left_in(run) == expected


# --------------------------------- Interrupted ---------------------------------


def test_deleted_merge_entry_is_registered_again(
    pipeline, tables, session, count_rows, add_target
):
    target = add_target(session.name, "registered twice", [[63, 66]])
    call = _settings(session.name, "good", target, DEFAULT, "mad_default")
    first = pipeline.run_lfp_v2(**call, bands="ripple_150_250")
    before = count_rows()
    entry = tables.output & {"merge_id": first.lfp_merge_id}
    entry.super_delete(warn=False, safemode=False)
    assert tables.lfp & first.lfp_key
    assert not tables.output.LFPV2 & first.lfp_key
    assert not tables.band & first.band_keys["ripple_150_250"]

    assert pipeline.preflight_lfp_v2(**call, bands="ripple_150_250")
    results = pipeline.find_lfp_results(session.name)
    row = results[results.target_interval_list_name == target]
    assert list(row.lfp_merge_id) == [None]

    second = pipeline.run_lfp_v2(**call, bands="ripple_150_250")
    assert second.lfp_merge_id == first.lfp_merge_id
    assert second.computed == {"Artifacts", "ripple_150_250"}
    after = count_rows()
    for table in (tables.output, tables.lfp, tables.artifacts, tables.band):
        assert after[table.full_table_name] == before[table.full_table_name]


def test_failed_band_keeps_what_came_before(
    pipeline, tables, session, monkeypatch, add_target
):
    call = dict(
        nwb_file_name=session.name,
        lfp_electrode_group_name="good",
        target_interval_list_name=add_target(session.name, "fails", [[62, 68]]),
        artifact_params_name="mad_default",
        bands=BANDS,
    )
    compute = tables.band.make_compute

    def fail(self, key, params, *args):
        if params["lfp_band_params_name"] == "ripple_150_250":
            raise OSError("disk is full")
        return compute(self, key, params, *args)

    with monkeypatch.context() as patch:
        patch.setattr(tables.band, "make_compute", fail)
        with pytest.raises(RuntimeError) as error:
            pipeline.run_lfp_v2(**call)
    for text in (
        "failed at the stage 'ripple_150_250': OSError: disk is full",
        "kept: LFP, Artifacts, Band electrodes, theta_5_11.",
        "repeat the call",
    ):
        assert text in str(error.value)
    assert isinstance(error.value.__cause__, OSError)
    # Nothing is left that would stop a populate of the whole table.
    target = {"target_interval_list_name": call["target_interval_list_name"]}
    assert (tables.band_selection & target).fetch(
        "lfp_band_params_name"
    ).tolist() == ["theta_5_11"]

    run = pipeline.run_lfp_v2(**call)
    assert run.computed == {"ripple_150_250"}
    lines = _stage_lines(run.summary())
    assert [line[0] for line in lines.values()] == [
        "reused",
        "reused",
        "reused",
        "computed",
    ]


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
@pytest.mark.parametrize("stage", ["LFP", "ripple_150_250"])
def test_stopped_run_leaves_nothing_behind(
    pipeline, common, tables, session, monkeypatch, add_target, stage, error
):
    """Neither its file nor the selection, also after Ctrl-C."""
    from spyglass.lfp.v2 import lfp, lfp_band

    target = add_target(session.name, f"{stage} {error.__name__}", [[62, 68]])
    call = _settings(session.name, "good", target, DEFAULT, "none")
    module, selection = {
        "LFP": (lfp, tables.selection),
        "ripple_150_250": (lfp_band, tables.band_selection),
    }[stage]
    if stage != "LFP":
        pipeline.run_lfp_v2(**call)

    def fail(*args, **kwargs):
        raise error("stopped")

    folder = Path(common.AnalysisNwbfile()._analysis_dir)
    before = set(folder.rglob("*.nwb"))
    with monkeypatch.context() as patch:
        patch.setattr(module, "filter_and_decimate", fail)
        with pytest.raises((RuntimeError, KeyboardInterrupt), match="stopped"):
            pipeline.run_lfp_v2(**call, bands="ripple_150_250")
    assert set(folder.rglob("*.nwb")) == before
    assert not selection & {"target_interval_list_name": target}
    assert stage in pipeline.run_lfp_v2(**call, bands="ripple_150_250").computed


@pytest.mark.parametrize("electrodes", [[2], [2, 9]])
def test_group_name_that_another_run_took(
    pipeline, tables, session, monkeypatch, electrodes
):
    """After the preflight, for the same electrodes or for others."""
    group = f"parallel {electrodes}"
    tables.group.create_lfp_electrode_group(session.name, group, [2, 5, 9])
    preflight = pipeline.preflight_lfp_v2

    def preflight_then_wait(*args, **kwargs):
        report = preflight(*args, **kwargs)
        tables.band_group.create_group(
            session.name, group, report.band_electrode_group_name, electrodes
        )
        return report

    monkeypatch.setattr(pipeline, "preflight_lfp_v2", preflight_then_wait)
    run = pipeline.run_lfp_v2(
        session.name,
        group,
        "quiet",
        artifact_params_name="none",
        bands="ripple_150_250",
        band_electrodes=[2],
    )
    is_same = electrodes == [2]
    assert run.made_band_electrode_group != is_same
    (key,) = run.band_keys.values()
    assert key["lfp_band_electrode_group_name"] == (
        "electrodes_1" if is_same else "electrodes_2"
    )
    assert list(run.band("ripple_150_250").fetch1_dataframe()) == [2]


@pytest.mark.parametrize("stage", ["LFP", "Artifacts", "ripple_150_250"])
def test_same_run_in_another_process(
    pipeline, tables, session, monkeypatch, add_target, stage
):
    """The other one is faster, and its result is used."""
    target = add_target(session.name, f"twice {stage}", [[62, 68]])
    table = {"LFP": tables.lfp, "Artifacts": tables.artifacts}.get(
        stage, tables.band
    )
    compute = table.make_compute

    def compute_slowly(self, key, *args):
        monkeypatch.undo()
        table.populate(key)
        # In one process, the end of that populate also closes this one.
        monkeypatch.setattr(table, "_allow_insert", True)
        return compute(self, key, *args)

    monkeypatch.setattr(table, "make_compute", compute_slowly)
    run = pipeline.run_lfp_v2(
        session.name,
        "good",
        target,
        artifact_params_name="none",
        bands="ripple_150_250",
    )
    others = {"LFP", "Artifacts", "ripple_150_250"} - {stage}
    assert run.computed == others
    assert len(run.band("ripple_150_250")) == 1


def test_failure_keeps_a_selection_that_was_there(
    pipeline, tables, session, monkeypatch, add_target
):
    key = {
        "nwb_file_name": session.name,
        "lfp_electrode_group_name": "good",
        "target_interval_list_name": add_target(
            session.name, "selected before", [[62, 68]]
        ),
        "lfp_params_name": DEFAULT,
    }
    tables.selection.insert_selection(key)

    def fail(self, *args):
        raise OSError("disk is full")

    monkeypatch.setattr(tables.lfp, "make_compute", fail)
    with pytest.raises(RuntimeError, match="disk is full"):
        pipeline.run_lfp_v2(**key)
    assert tables.selection & key
    (tables.selection & key).delete_quick()


# ---------------------------------- Look up ----------------------------------


@pytest.mark.slow
def test_find_results_across_settings(
    pipeline,
    tables,
    ingest_recording,
    make_lfp,
    detect_in,
    populate_band,
):
    """Two bands and two artifact settings on one LFP, and an LFP of v1."""
    times = np.arange(100_000) / 10_000
    wave = 100 * np.sin(2 * np.pi * 8 * times)[:, None] * [1, 2]
    name = ingest_recording("lfpv2found", wave, [2, 5], timestamps=times)
    tables.group.create_lfp_electrode_group(name, "ca1", [2, 5])
    empty = pipeline.find_lfp_results(name)
    assert empty.empty

    call = _settings(name, "ca1", RAW_TIMES, DEFAULT)
    runs = {
        artifacts: pipeline.run_lfp_v2(
            **{**call, "artifact_params_name": artifacts, "bands": BANDS}
        )
        for artifacts in ("mad_default", "none")
    }
    assert runs["none"].lfp_merge_id == runs["mad_default"].lfp_merge_id
    assert runs["none"].computed == {"Artifacts", *BANDS}
    v1_id, _ = make_lfp("LFPV1", name, "ca1", [2, 5])
    band_key = {
        **detect_in(name, v1_id, "none"),
        "lfp_electrode_group_name": "ca1",
        "lfp_band_electrode_group_name": "electrodes_1",
        "lfp_band_params_name": "theta_5_11",
        "target_interval_list_name": RAW_TIMES,
    }
    populate_band(band_key)

    found = pipeline.find_lfp_results(name)
    assert list(found.columns) == list(empty.columns)
    assert list(found.result) == ["LFP", *["band"] * 5]
    assert list(found.lfp_merge_id) == [runs["none"].lfp_merge_id] * 5 + [v1_id]
    assert list(found.lfp_params_name) == [DEFAULT] * 5 + [None]
    settings = zip(found.lfp_artifact_params_name, found.lfp_band_params_name)
    assert sorted(list(settings)[1:5]) == sorted(
        (artifacts, band) for artifacts in runs for band in BANDS
    )
    assert found.loc[0, "lfp_band_params_name"] is None
    assert set(found.lfp_electrode_group_name) == {"ca1"}
    assert set(found.target_interval_list_name) == {RAW_TIMES}
    np.testing.assert_allclose(found.rate_hz, 1000)
    for i, row in found.iterrows():
        # A row leads back to its result.
        table = tables.lfp if row.result == "LFP" else tables.band
        result = table & row.to_dict()
        assert len(result) == 1
        valid = np.array(result.fetch1_dataframe().attrs["valid_times"])
        assert row.valid_s == pytest.approx(np.sum(valid[:, 1] - valid[:, 0]))

    with pytest.raises(ValueError, match="'none_.nwb' does not exist"):
        pipeline.find_lfp_results("none_.nwb")


def test_find_results_of_two_lfp_params(pipeline, session, add_target):
    """The LFPs differ in nothing else."""
    target = add_target(session.name, "two params", [[62, 65]])
    ids = {
        params: pipeline.run_lfp_v2(
            session.name,
            "good",
            target,
            lfp_params_name=params,
            artifact_params_name="none",
            bands="ripple_150_250",
            band_electrodes=[5, 2],
            references={2: 9},
        ).lfp_merge_id
        for params in (DEFAULT, "v1_400_425_1khz")
    }
    found = pipeline.find_lfp_results(session.name)
    found = found[found.target_interval_list_name == target]
    assert list(found.result) == ["LFP", "band"] * 2
    assert list(found.lfp_params_name) == [n for n in ids for _ in range(2)]
    assert list(found.lfp_merge_id) == [
        i for i in ids.values() for _ in range(2)
    ]
    assert list(found.electrodes) == [[2, 5, 9], [2, 5]] * 2
    assert list(found.references) == [None, {2: 9}] * 2


def test_describe_electrodes(pipeline, tables, session):
    found = pipeline.describe_lfp_electrodes(session.name)
    assert list(found.index) == [2, 5, 9, 11]
    assert list(found.bad_channel) == [False, False, False, True]
    assert set(found.region_name) == {"CA1"}
    assert set(found.electrode_group_name) == {"0"}
    for electrode, groups in found.lfp_electrode_groups.items():
        rows = tables.group.LFPElectrode & {
            "nwb_file_name": session.name,
            "electrode_id": electrode,
        }
        assert groups == sorted(rows.fetch("lfp_electrode_group_name"))
    assert "ca1" in found.lfp_electrode_groups[11]
    assert "good" not in found.lfp_electrode_groups[11]


@pytest.mark.slow
def test_export_holds_one_session(
    pipeline, tables, session, second_session, add_target, exported_sessions
):
    """Nothing of another session, and nothing for looking around."""
    add_target(second_session, "quiet", [[2, 8]])
    tables.group.create_lfp_electrode_group(second_session, "ca1", [2, 5])
    call = ("ca1", "quiet", DEFAULT, "mad_default", BANDS)
    pipeline.run_lfp_v2(**_settings(second_session, *call))

    def use():
        run = pipeline.run_lfp_v2(**_settings(session.name, *call))
        run.summary()
        run.band("theta_5_11").plot_example()

    sessions = exported_sessions(use)
    assert tables.band.full_table_name in sessions
    assert {t: s for t, s in sessions.items() if s != {session.name}} == {}

    def look():
        pipeline.find_lfp_results(session.name)
        pipeline.describe_lfp_electrodes(session.name)

    assert set(exported_sessions(look)) <= {"`common_session`.`_session`"}


# ---------------------------------- Helpers ----------------------------------


def test_defaults_can_be_repeated(pipeline, count_rows):
    before = count_rows()
    pipeline.initialize_lfp_v2_defaults()
    assert count_rows() == before


def test_duration(pipeline):
    """Overlaps count once, and order does not matter."""
    duration = pipeline._duration
    assert duration([[5, 6], [0, 2], [1, 3], [1.5, 2]]) == pytest.approx(4)
    assert duration(np.empty((0, 2))) == 0


@pytest.mark.parametrize(
    "counts, text",
    [
        ({9: 1}, "9 (1)"),
        ({1: 2, 4: 7, 5: 2}, "4 (7), 1 (2), 5 (2)"),
        (
            {e: e for e in range(1, 108)},
            "107 (107), 106 (106), 105 (105), 104 (104), 103 (103) and 102 "
            "others",
        ),
    ],
)
def test_electrodes_with_most_artifacts_come_first(pipeline, counts, text):
    assert pipeline._counts(counts) == text


@pytest.mark.parametrize(
    "electrodes, text",
    [
        ([3], "3"),
        ([5, 4], "4, 5"),
        ([0, 1, 2, 3, 7, 9, 10, 11], "0-3, 7, 9-11"),
    ],
)
def test_electrode_ranges(pipeline, electrodes, text):
    assert pipeline._ranges(electrodes) == text
