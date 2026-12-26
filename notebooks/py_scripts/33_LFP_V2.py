# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.17.2
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# # LFP V2
#

# ## Overview
#

# _Developer Note:_ if you may make a PR in the future, be sure to copy this
# notebook, and use the `gitignore` prefix `temp` to avoid future conflicts.
#
# This is one notebook in a multi-part series on Spyglass.
#
# - To set up your Spyglass environment and database, see
#   [the Setup notebook](./00_Setup.ipynb)
# - For additional info on DataJoint syntax, including table definitions and
#   inserts, see
#   [the Insert Data notebook](./02_Insert_Data.ipynb)
#
# This notebook makes an LFP from raw data, finds artifacts in it, and filters
# it to theta and ripple bands with version 2 of the LFP pipeline. The
# [LFP page](https://lorenfranklab.github.io/spyglass/latest/Features/LFP/) of
# the documentation says how it differs from version 1 and lists its limits.
#
# **To detect ripples, use version 1 for now**: the
# [LFP](./30_LFP.ipynb) and [Ripple Detection](./32_Ripple_Detection.ipynb)
# notebooks. Ripple detection cannot read version 2 bands yet.
#

# ## Imports
#

# +
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spyglass.common import IntervalList
from spyglass.lfp import LFPElectrodeGroup, LFPOutput
from spyglass.lfp.v2.lfp import LFPV2, LFPParams, LFPSelection
from spyglass.lfp.v2.lfp_artifact import (
    LFPArtifactDetection,
    LFPArtifactParams,
    LFPArtifactSelection,
)
from spyglass.lfp.v2.lfp_band import (
    LFPBandElectrodeGroup,
    LFPBandParams,
    LFPBandSelection,
    LFPBandV2,
)
from spyglass.lfp.v2.pipeline import (
    describe_lfp_electrodes,
    find_lfp_results,
    initialize_lfp_v2_defaults,
    preflight_lfp_v2,
    run_lfp_v2,
)

# ignore datajoint+jupyter async warnings
import warnings

warnings.simplefilter("ignore", category=DeprecationWarning)
warnings.simplefilter("ignore", category=ResourceWarning)
# -

# ## Select data
#

# We use the session from the [Insert Data notebook](./02_Insert_Data.ipynb).
# Session names in the database end in `_.nwb`.
#

nwb_file_name = "minirec20230622_.nwb"

# ## Shipped parameters
#

# Every setting is a named row in a parameter table. Insert the rows that come
# with Spyglass. This is needed once for each database, and is safe to repeat.
#

initialize_lfp_v2_defaults()

# `LFPParams` describes how raw data become LFP: which frequencies to keep and
# the output sampling rate. Use `lowpass_400_1khz` unless you need to compare
# with version 1. `v1_400_425_1khz` is for that comparison.
#

LFPParams()

# `LFPArtifactParams` describes how to find artifacts. Its `params` column is a
# dictionary, so we fetch the rows to see the values. The section on artifacts
# below says when to use each.
#

LFPArtifactParams().fetch(as_dict=True)

# `LFPBandParams` describes the bands. Frequencies between `low_pass_hz` and
# `high_pass_hz` are kept. Those below `low_stop_hz` and above `high_stop_hz`
# are removed.
#

LFPBandParams()

# ## Choose electrodes
#

# `describe_lfp_electrodes` lists the electrodes of a session, their brain
# region, whether they are marked as bad, and which LFP electrode groups already
# have them.
#

electrodes = describe_lfp_electrodes(nwb_file_name)
electrodes

# In your own data, you would choose by region and leave out bad channels:
#
# ```python
# is_wanted = (electrodes.region_name == "CA1") & ~electrodes.bad_channel
# lfp_electrode_ids = list(electrodes.index[is_wanted])
# ```
#
# The example file has the same region for every electrode, so here we take the
# first electrode of each tetrode.
#

lfp_electrode_ids = list(
    electrodes.groupby("electrode_group_name").head(1).index
)
print(lfp_electrode_ids)

# Give this set of electrodes a name. The LFP is made for all electrodes in the
# group, so include any that you want to use as a reference later.
#
# Do not add electrodes to a group once it has an LFP, because its name would no
# longer say what is in that LFP. Version 2 refuses to reuse such an LFP. Make a
# new group instead.
#

# +
lfp_electrode_group_name = "one per tetrode"
group_key = {
    "nwb_file_name": nwb_file_name,
    "lfp_electrode_group_name": lfp_electrode_group_name,
}

if not LFPElectrodeGroup & group_key:
    LFPElectrodeGroup.create_lfp_electrode_group(
        nwb_file_name=nwb_file_name,
        group_name=lfp_electrode_group_name,
        electrode_list=lfp_electrode_ids,
    )

LFPElectrodeGroup.LFPElectrode & group_key
# -

# ## Settings
#

# These are the choices that make up a run. We keep them in one dictionary, to
# check them first and then run exactly the same settings.
#
# - `target_interval_list_name`: the times to use. `raw data valid times` is the
#   whole recording. The names for a session are in `IntervalList`.
# - `artifact_params`: how to find artifacts. There is no default when you ask
#   for bands. Write `"none"` if you want to keep artifacts.
# - `bands`: names in `LFPBandParams`. Leave this out to make only the LFP.
# - `band_electrodes`: the electrodes to filter to these bands. Leave this out
#   to use the whole group.
#

IntervalList & {"nwb_file_name": nwb_file_name}

settings = dict(
    nwb_file_name=nwb_file_name,
    lfp_electrode_group_name=lfp_electrode_group_name,
    target_interval_list_name="raw data valid times",
    lfp_params="lowpass_400_1khz",
    artifact_params="mad_default",
    bands=["theta_5_11", "ripple_150_250"],
    band_electrodes=[0, 4, 64],
)

# ## Check before running
#

# `preflight_lfp_v2` takes the same settings as the run. It reads no signal and
# inserts nothing. It says what is already stored, what would be made, the
# output rate, and the edge margin of each band (explained below).
#

print(preflight_lfp_v2(**settings).summary())

# If something is wrong, it lists the problems it finds, each with a fix. Here
# is a call with two mistakes.
#

print(
    preflight_lfp_v2(
        **{**settings, "bands": ["theta"], "band_electrodes": [0, 1]}
    ).summary()
)

# ## Run
#

# `run_lfp_v2` repeats the check, makes the LFP, finds its artifacts, and makes
# each band. It logs its warnings, which are also in the summary. Running the
# same settings again reuses what is stored.
#

run = run_lfp_v2(**settings)

print(run.summary())

# Line by line:
#
# - **First line**: the session, the LFP electrode group and the target
#   interval.
# - **LFP**: `computed` means that this call made it, `reused` that it was
#   stored already. The rate is the true one, measured from the timestamps. The
#   valid share leaves out a few ms at each gap and end of the recording.
# - **Artifacts**: how many were found on enough electrodes to count, and how
#   much of the time is left without them.
# - **theta_5_11** and **ripple_150_250**: the share of the time that you can
#   use. It is smaller than the share in the line above, because each band also
#   loses its edge margin beside every artifact, gap and end, and any stretch
#   shorter than 1 s that is left. **Check this number first.** If it is low,
#   see the section on artifacts and margins.
# - **LFP electrodes** and **Band electrodes**: what was filtered, and the
#   reference of each band electrode. The group in parentheses is a row in
#   `LFPBandElectrodeGroup`, which the run made for you.
# - **LFP merge id**: identifies this LFP in `LFPOutput`.
# - **Warnings**: what to look at before you use the results. Three electrodes
#   have artifacts of their own. They stay in the bands, because too few other
#   electrodes had them. Look at them with `plot_example` (below), and leave out
#   an electrode that has many, such as 64.
#

# ## Load the results
#

# ### LFP
#
# Values are in microvolts. Columns are electrode ids. The index is time in
# seconds. Samples beside gaps and ends are included, but they are not reliable.
# `lfp_df.attrs["valid_times"]` lists the start and stop of the others.
#

lfp_df = run.lfp().fetch1_dataframe()
lfp_df

# ### A band
#
# Samples outside the valid times are `NaN`, so you cannot mistake them for
# data. A message says how many there are. To see what was stored there, use
# `fetch1_dataframe(include_invalid=True)`. Here we show only the valid ones.
#

theta_df = run.band("theta_5_11").fetch1_dataframe()
theta_df.dropna()

# The unit and the valid times come with the dataframe. Each row of the valid
# times is the start and stop of one stretch, in seconds. We subtract the start
# of the recording to make them easier to read. There are two stretches, one on
# each side of a gap of 21 s in this recording.
#

print(theta_df.attrs["unit"])
print(np.array(theta_df.attrs["valid_times"]) - lfp_df.index[0])

# The valid times are also stored in `IntervalList`, for use with other tables.
#

theta_interval_name = run.band("theta_5_11").fetch1("interval_list_name")
IntervalList & {
    "nwb_file_name": nwb_file_name,
    "interval_list_name": theta_interval_name,
}

# ### Phase and power
#
# Phase runs from 0 to 2 pi, and 0 is the lowest point of the wave, as in
# version 1. Power is the squared amplitude, in uV^2. Both are `NaN` outside the
# valid times.
#

theta_phase = run.band("theta_5_11").compute_signal_phase(electrode_list=[0])
theta_power = run.band("theta_5_11").compute_signal_power(electrode_list=[0])
theta_power.dropna()

# +
plot_start = theta_df.attrs["valid_times"][0][0]
plot_stop = plot_start + 2  # seconds

fig, axes = plt.subplots(
    3, 1, figsize=(10, 6), sharex=True, layout="constrained"
)
for ax, frame, label in zip(
    axes,
    (theta_df, theta_phase, theta_power),
    ("Theta (uV)", "Phase (rad)", "Power (uV^2)"),
):
    trace = frame.loc[plot_start:plot_stop, 0]
    ax.plot(trace.index - plot_start, trace)
    ax.set_ylabel(label)
axes[0].set_title("Theta, electrode 0")
axes[-1].set_xlabel("Time (s)")
plt.show()
# -

# ### Look at the filter and at an example
#
# `plot_response` shows which frequencies the filter keeps (left) and how far it
# reaches in time (right). The shaded part on the right is the edge margin.
#
# We store the figure in `fig`, because Jupyter would otherwise draw it twice.
#

fig = (LFPBandParams & {"lfp_band_params_name": "theta_5_11"}).plot_response()

# `plot_example` draws a band under the LFP that it was made from. It chooses a
# time with an artifact, if there is one.
#
# - Orange: an artifact. The band was made from a straight line here, so it is
#   not data.
# - Gray: too close to an artifact, a gap or an end.
# - Blue line: valid samples.
#
# Always look at a few of these before you use a band. Check that the orange
# parts are artifacts and not signal that you want to keep.
#

fig = run.band("theta_5_11").plot_example()

# You can choose the electrode, the start and the duration. Here is electrode
# 64, which the summary warned about. The purple part is an artifact that was
# left in, because too few other electrodes had it.
#

fig = run.band("theta_5_11").plot_example(
    electrode=64,
    start=theta_df.attrs["valid_times"][0][0],
    duration_s=9,
)

# ## Artifacts and margins
#

# ### How much time an artifact costs
#
# A filter mixes each sample with its neighbors, so an artifact also spoils the
# band beside it. The edge margin is the time beside an artifact, a gap or an
# end that is not valid. It depends on the filter's transition, the step from
# removed to kept frequencies. The narrower the step, the longer the margin. It
# is 1 Hz for theta and 10 Hz for ripple.
#

margins = pd.DataFrame(
    [
        {"band": name, "margin_s": run.band(name).fetch1("edge_margin_s")}
        for name in settings["bands"]
    ]
)
margins["lost_per_artifact_s"] = 2 * margins["margin_s"]
margins.round(3)

# So one artifact costs theta about 1.1 s, plus the artifact itself. The same
# margin is lost once at each end of the LFP and on each side of a gap.
# Artifacts that are close together share their margins. Valid stretches shorter
# than `min_segment_s` (1 s for the shipped parameters) are left out as well.
#
# ### Choosing artifact parameters
#
# - `mad_default` marks samples that are far from the electrode's median,
#   compared with how much that electrode varies. It adapts to each electrode.
#   Start with this one.
# - `difference_default` marks fast changes above a threshold in microvolts. Use
#   it only if you know how large your artifacts are. It can mark many ripples as
#   artifacts.
# - `none` keeps everything.
#
# The first two count an artifact only if enough electrodes have it at the same
# time. This is the `proportion_above_thresh`. If it is low, ripples can be marked
# as artifacts. The
# [LFP page](https://lorenfranklab.github.io/spyglass/latest/Features/LFP/#artifacts)
# says how often this happened in 14 recordings.
#
# Try more than one. The LFP is reused, so only the artifacts and the bands are
# made again. We already have `mad_default` from the run above.
#

for artifact_params in ["none", "difference_default"]:
    run_lfp_v2(**{**settings, "artifact_params": artifact_params})

# `find_lfp_results` lists what is stored for a session. `valid_s` is the
# duration of the valid times in seconds.
#

results = find_lfp_results(nwb_file_name)
is_comparable = (
    (results.lfp_merge_id == run.lfp_merge_id)
    & (results.target_interval_list_name == "raw data valid times")
    & (results.lfp_band_electrode_group_name == "electrodes_1")
)
results[is_comparable].pivot(
    index="lfp_artifact_params_name",
    columns="lfp_band_params_name",
    values="valid_s",
).round(2)

# The numbers say how much time you lose, not which one is right. Look at
# `plot_example` for that.
#
# ### Choosing references
#
# `references` gives the electrode to subtract from each band electrode, as
# `{electrode: reference}`. The reference has to be in the LFP electrode group.
# Electrodes that you leave out are not referenced. The stored LFP is never
# referenced, only the bands are.
#
# Choose a quiet reference. An artifact on the reference ends up in every
# electrode that uses it, so it is always removed from the bands, even if no
# other electrode has it. Compare a quiet reference (28) with a noisy one (64).
#

referenced = run_lfp_v2(
    **{**settings, "band_electrodes": [0, 4], "references": {0: 28, 4: 28}}
)
print(referenced.summary())

noisy_reference = run_lfp_v2(
    **{**settings, "band_electrodes": [0, 4], "references": {0: 64, 4: 64}}
)
print(noisy_reference.summary())

# The second summary has a line for the artifacts on the reference, and less
# valid time.
#
# ### Ask for a longer interval than you need
#
# A band has no data beyond the ends of the LFP, so it loses its margin there.
# Say that you need these 4 s:
#

# +
epoch_start = (
    IntervalList
    & {"nwb_file_name": nwb_file_name, "interval_list_name": "01_s1"}
).fetch1("valid_times")[0, 0]
need_start, need_stop = epoch_start + 3, epoch_start + 7

IntervalList.insert1(
    {
        "nwb_file_name": nwb_file_name,
        "interval_list_name": "lfp v2 tutorial 4 s",
        "valid_times": np.array([[need_start, need_stop]]),
    },
    skip_duplicates=True,
)
# -

# If the LFP covers only those times, theta loses 0.553 s at each end.
#

short_run = run_lfp_v2(
    **{**settings, "target_interval_list_name": "lfp v2 tutorial 4 s"}
)
short_theta_df = short_run.band("theta_5_11").fetch1_dataframe()
print(f"{short_theta_df[0].notna().mean():.1%} of the 4 s are valid")

# Our first run covers the whole recording. Cut the same 4 s out of it, and
# nothing is lost.
#

print(
    f"{theta_df.loc[need_start:need_stop, 0].notna().mean():.1%} "
    "of the 4 s are valid"
)

# ## Find results later
#

# You can come back weeks later without the `run` object. `find_lfp_results`
# lists each LFP of the session, followed by its bands.
#

results = find_lfp_results(nwb_file_name)
results.drop(columns=["nwb_file_name", "interval_list_name"])

# A row of this list restricts the table of its result.
#

# +
is_mine = (
    (results.lfp_electrode_group_name == lfp_electrode_group_name)
    & (results.lfp_band_params_name == "theta_5_11")
    & (results.target_interval_list_name == "raw data valid times")
    & (results.lfp_artifact_params_name == "mad_default")
    & (results.lfp_band_electrode_group_name == "electrodes_1")
)
band_key = results[is_mine].iloc[0].to_dict()

LFPBandV2 & band_key
# -

# Other pipelines find an LFP through `LFPOutput`. Restrict it by `merge_id`.
# Restricting it by session or interval does not work: `LFPOutput` ignores names
# that are not its own columns and returns every LFP in the database. And if a
# version 1 and a version 2 LFP have the same electrode group and interval,
# their shared names fit both.
#

lfp_merge_id = band_key["lfp_merge_id"]
LFPOutput & {"merge_id": lfp_merge_id}

# `LFPOutput` also returns dataframes, but it numbers the columns from 0 instead
# of naming the electrodes. Use `LFPV2` for the electrode ids.
#

(LFPOutput & {"merge_id": lfp_merge_id}).fetch1_dataframe().head()

# ## The same run, table by table
#

# `run_lfp_v2` only calls the tables. You can call them yourself, for example to
# use them in a script. Each step has a selection table, where you say what you
# want, and a result table, which you populate. `insert_selection` checks your
# choice and returns the key.
#
# Here we repeat the run from above. Everything is stored already, so nothing is
# computed again.
#
# **1. LFP.** `populate` also registers the LFP in `LFPOutput`.
#

# +
lfp_key = LFPSelection.insert_selection(
    {
        "nwb_file_name": nwb_file_name,
        "lfp_electrode_group_name": lfp_electrode_group_name,
        "target_interval_list_name": "raw data valid times",
        "lfp_params_name": "lowpass_400_1khz",
    }
)
LFPV2.populate(lfp_key)

lfp_merge_id = (LFPOutput.LFPV2 & lfp_key).fetch1("merge_id")
lfp_merge_id == run.lfp_merge_id
# -

# **2. Artifacts.** This step and the next ones also accept an LFP that you
# imported or made with version 1. The
# [LFP page](https://lorenfranklab.github.io/spyglass/latest/Features/LFP/#limits)
# says what to watch out for.
#

artifact_key = LFPArtifactSelection.insert_selection(
    {
        "nwb_file_name": nwb_file_name,
        "lfp_merge_id": lfp_merge_id,
        "lfp_artifact_params_name": "mad_default",
    }
)
LFPArtifactDetection.populate(artifact_key)
LFPArtifactDetection & artifact_key

# **3. Band electrodes.** You choose the name of this group. The run above named
# it `electrodes_1`.
#

band_group_key = LFPBandElectrodeGroup.create_group(
    nwb_file_name=nwb_file_name,
    lfp_electrode_group_name=lfp_electrode_group_name,
    lfp_band_electrode_group_name="electrodes_1",
    electrodes=[0, 4, 64],
    references=None,
)
LFPBandElectrodeGroup.Electrode & band_group_key

# **4. Band.**
#

theta_key = LFPBandSelection.insert_selection(
    {
        **artifact_key,
        **band_group_key,
        "lfp_band_params_name": "theta_5_11",
        "target_interval_list_name": "raw data valid times",
    }
)
LFPBandV2.populate(theta_key)
theta_key == run.band_keys["theta_5_11"]

# The tables can do one thing that `run_lfp_v2` cannot: make a band for a
# shorter interval than its LFP. This stores less, and theta loses no margin at
# the ends of the interval, because the filter sees the LFP on both sides.
#

# +
short_key = LFPBandSelection.insert_selection(
    {**theta_key, "target_interval_list_name": "lfp v2 tutorial 4 s"}
)
LFPBandV2.populate(short_key)

short_theta_df = (LFPBandV2 & short_key).fetch1_dataframe()
print(f"{short_theta_df[0].notna().mean():.1%} of the 4 s are valid")
# -

# ## Your own parameters
#

# Insert a row with a new name. A stored row never changes, because results
# depend on it: the same name with other values raises an error. Put the values
# in the name, so that others know what it does.
#
# Here is a theta filter with wider transitions: 2 Hz on each side instead of 1.
# It lets through more of the neighboring frequencies, but its margin is
# shorter.
#

# +
LFPBandParams().insert1(
    {
        "lfp_band_params_name": "theta_5_11_transition_2hz",
        "low_stop_hz": 3,
        "low_pass_hz": 5,
        "high_pass_hz": 11,
        "high_stop_hz": 13,
        "target_sampling_rate": None,  # keep the rate of the LFP
        "min_segment_s": 1,
    }
)

fig = (
    LFPBandParams & {"lfp_band_params_name": "theta_5_11_transition_2hz"}
).plot_response()
# -

wide_run = run_lfp_v2(**{**settings, "bands": ["theta_5_11_transition_2hz"]})
print(wide_run.summary())

# `LFPParams` and `LFPArtifactParams` work the same way. For artifacts, give the
# name of the algorithm and all of its parameters. Thresholds of the
# `difference` algorithm are in microvolts. The threshold of the `mad` algorithm
# is a multiple of the electrode's own spread, similar to standard deviations.
#

LFPArtifactParams().insert1(
    {
        "lfp_artifact_params_name": "mad_8_prop_0.2_window_50ms",
        "algorithm": "mad",
        "params": {
            "mad_thresh": 8,
            "proportion_above_thresh": 0.2,
            "removal_window_ms": 50,
        },
    }
)
LFPArtifactParams & {"lfp_artifact_params_name": "mad_8_prop_0.2_window_50ms"}

# ## Next Steps
#
# - The [LFP page](https://lorenfranklab.github.io/spyglass/latest/Features/LFP/)
#   explains what changed since version 1, and the limits of version 2.
# - To detect ripples, make the LFP and the ripple band with version 1. See the
#   [LFP](./30_LFP.ipynb) and [Ripple Detection](./32_Ripple_Detection.ipynb)
#   notebooks.
#
