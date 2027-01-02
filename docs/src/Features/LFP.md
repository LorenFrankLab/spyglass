# LFP

This page is about version 2 of the LFP pipeline, in `spyglass.lfp.v2`. It says
what changed since version 1 (`LFPV1` and `LFPBandV1`), which old setting became
which new one, and what version 2 cannot do.

To learn how to use it, start with the
[LFP V2 notebook](../notebooks/33_LFP_V2.ipynb).

**To detect ripples, keep using version 1.** See [Limits](#limits).

## Overview

The pipeline has three steps. Each has a table of parameters, a selection table
where you say what you want, and a result table.

| Step      | Parameters          | Selection              | Result                 |
| --------- | ------------------- | ---------------------- | ---------------------- |
| LFP       | `LFPParams`         | `LFPSelection`         | `LFPV2`                |
| Artifacts | `LFPArtifactParams` | `LFPArtifactSelection` | `LFPArtifactDetection` |
| Band      | `LFPBandParams`     | `LFPBandSelection`     | `LFPBandV2`            |

`LFPV2` rows are also registered in `LFPOutput`. The electrodes of a band, and
the reference of each, are in `LFPBandElectrodeGroup`. Some names are the same
as in version 1, so check that you import these tables from `spyglass.lfp.v2`.

`spyglass.lfp.v2` also has functions for everyday use:

| Function                     | What it does                                       |
| ---------------------------- | -------------------------------------------------- |
| `initialize_lfp_v2_defaults` | Inserts the shipped parameters                     |
| `describe_lfp_electrodes`    | Lists the electrodes of a session                  |
| `preflight_lfp_v2`           | Checks your settings, and says how to fix problems |
| `run_lfp_v2`                 | Does all three steps, and logs what to look at     |
| `find_lfp_results`           | Lists the LFPs and bands that a session has        |

## What changed since version 1

Values from version 2 differ from those of version 1, even with the same filter
frequencies. These are the reasons.

**Microvolts.** Version 2 stores microvolts, as 32-bit numbers. So its files are
twice as large as those of version 1 if the raw data are 16-bit. Version 1
stores the numbers of the raw file (counts), as whole numbers if the raw data
are. The two have the same size only if one raw count is 1 uV, which means that
the `conversion` of the raw series is 1e-6.

**True sampling rate.** Version 2 measures the sampling rate from the raw data
and designs the filter for it. It stores the output rate without rounding, so
you may see 999.99 Hz. Version 1 stores a whole number, and always rounds the
downsampling factor down. For raw data at 29,999 Hz and a target of 1000 Hz, it
keeps every 29th sample, which gives about 1034 Hz.

**No filtering across gaps.** A gap is a step between two timestamps of more
than 1.75 samples. Version 2 filters each stretch without gaps on its own.
Before the first and after the last sample of a stretch, it repeats that sample.
The band filter of version 1 treats the samples on both sides of a gap as
neighbors.

**Real data beyond the interval.** If you ask for a part of the recording,
version 2 also reads the raw data just outside it, so nothing is lost at the
edges of that part. The LFP filter of version 1 acts as if the signal were zero
there, unless the interval does not fit in memory.

**Artifacts are removed before filtering.** In version 1, you filter only the
times without artifacts, but the filter still reads the artifact beside them. So
the artifact leaks into samples that count as good. Version 2:

1. finds artifacts on the LFP, before any reference is subtracted;
2. subtracts the references;
3. replaces each artifact by a straight line between the samples beside it;
4. filters;
5. leaves the artifact and an edge margin on each side out of the valid times.

An artifact on a reference electrode is always removed from the bands that use
it, because the subtraction copies it to every channel. The stored LFP is never
changed.

**Edge margins.** Near a gap, an artifact or an end of the LFP, a filter lacks
real data on one side. Version 2 leaves these samples out of the valid times.
Version 1 keeps them. The margin depends on the filter:

| Parameters         | Margin on each side |
| ------------------ | ------------------- |
| `lowpass_400_1khz` | 5 ms                |
| `v1_400_425_1khz`  | 19 ms               |
| `ripple_150_250`   | 53 ms               |
| `theta_5_11`       | 553 ms              |

Beyond the margin the error is small, but not zero. We cut real recordings of 28
rats at 2240 random places. Just beyond the margin, 99% of the errors were at
most 0.17 standard deviations of the band. The largest were 0.5 for theta and
1.0 for ripple. Beside artifacts, the largest errors were 0.3 for theta in 40
simulated recordings, and up to 0.6 for ripple where the artifact covered part
of a ripple.

**Many short gaps cost a lot of theta.** Each gap costs theta its margin on both
sides, 1.1 s in all, and also any stretch between gaps that is then shorter than
1 s. With 333 gaps at random times in 18.6 minutes, 69% of the time was valid.
The ripple band loses 0.1 s at each gap. The preflight and the summary of a run
do not warn about this, so look at the valid share in the summary.

**Invalid samples are `NaN` when you load a band.** To see what was stored
there, use `fetch1_dataframe(include_invalid=True)`. The file itself still holds
the filtered straight lines and a margin on each side of your interval, and so
does what `fetch_nwb` returns. When you load an `LFPV2`, all samples are
included, also those near gaps and ends. Its valid times are in
`attrs["valid_times"]` of the dataframe.

**Phase up to the edges of the interval.** `LFPBandV2` stores a margin of the
band on each side of your interval. So phase and power are right up to its
edges, if the LFP goes on beyond them. Version 1 computes phase from the
interval alone, and across gaps. Phase means the same in both: 0 to 2 pi, with 0
at the lowest point of the wave.

## From version 1 to version 2

| Version 1                                                    | Version 2                                                                                             |
| ------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| `LFPElectrodeGroup`                                          | The same table                                                                                        |
| `FirFilterParameters`, `LFP 0-400 Hz`                        | `LFPParams`, `v1_400_425_1khz` for the same frequencies. The default is `lowpass_400_1khz`            |
| `filter_sampling_rate`                                       | No equivalent. The filter is designed for the true rate                                               |
| `LFPSelection`                                               | `LFPSelection`                                                                                        |
| `LFPSelection.target_sampling_rate`                          | `LFPParams.target_sampling_rate`                                                                      |
| `LFPV1`                                                      | `LFPV2`                                                                                               |
| `LFPArtifactDetectionParameters`                             | `LFPArtifactParams`                                                                                   |
| `default_mad`                                                | `mad_default`. It needs more than 25% of electrodes, not 10%. It removes 25 ms on each side, not 5 ms |
| `default_difference`                                         | No equivalent. In 14 animals it marked 34% of the ripples of the median animal as artifacts           |
| `default_difference_ref` and other `referencing`             | No equivalent. Artifacts are found without a reference                                                |
| `none`                                                       | `none`                                                                                                |
| `LFPArtifactDetectionSelection`                              | `LFPArtifactSelection`. It takes the `merge_id` of the LFP                                            |
| `LFPArtifactDetection`                                       | `LFPArtifactDetection`. Its `Electrode` part has the artifacts of each electrode                      |
| `LFPArtifactRemovedIntervalList`                             | No equivalent. The times without artifacts are in `IntervalList`                                      |
| `FirFilterParameters`, a bandpass filter                     | `LFPBandParams`                                                                                       |
| `LFPBandSelection.set_lfp_band_electrodes`                   | `LFPBandElectrodeGroup.create_group`, then `LFPBandSelection.insert_selection`                        |
| `reference_electrode_list`, with -1 for no reference         | `references`, a dictionary of electrode to reference. Leave an electrode out for no reference         |
| `lfp_band_sampling_rate`                                     | `LFPBandParams.target_sampling_rate`. `None` keeps the rate of the LFP                                |
| `min_interval_len`                                           | `LFPBandParams.min_segment_s`. It applies after artifacts and margins are left out                    |
| The list of times without artifacts, as `interval_list_name` | The name of the artifact parameters. Your target interval stays the one you chose                     |
| `LFPBandV1`                                                  | `LFPBandV2`                                                                                           |
| Dataframe columns numbered from 0                            | The electrode ids, so `df[4]` is electrode 4 and no longer the fifth one. Also from `LFPOutput`       |
| Columns `electrode 0`, `electrode 1` in phase and power      | Columns `0`, `1`: the electrode ids                                                                   |
| Names like `<interval> lfp band 1000Hz` in `IntervalList`    | A random name. Get it from the result with `fetch1("interval_list_name")`                             |
| `filter_name`, `filter_sampling_rate` in a key               | `lfp_params_name`, `lfp_band_params_name`. DataJoint ignores the old names without an error           |
| `RippleLFPSelection` and `RippleTimesV1`                     | No equivalent yet                                                                                     |

## Shipped parameters

`initialize_lfp_v2_defaults()` inserts these. A stored row never changes. To use
other values, insert a row with a new name.

Frequencies that a filter "keeps" change by less than 1% in amplitude. Of those
that it "removes", less than 1% is left. Between the two, the filter falls off.

### LFP

- `lowpass_400_1khz`: keeps up to 400 Hz, removes from 500 Hz on, 1000 Hz
    output. **Use this one** unless you have a reason not to.
- `v1_400_425_1khz`: keeps up to 400 Hz, removes from 425 Hz on, 1000 Hz output.
    Use it to compare with version 1, which has the same frequencies. Its filter
    is four times as long, so it loses more data at gaps. To get the same sample
    times as version 1, compare the whole recording. For a part of it, they can
    be up to one output sample apart, so interpolate before you subtract.

### Artifacts

- `mad_default`: marks samples that are more than 6 scaled median absolute
    deviations (MADs) from the electrode's median, on more than 25% of the
    electrodes. A scaled MAD is similar to a standard deviation. It removes 25
    ms on each side. **Start with this one**, because it adapts to each
    electrode.
- `none`: finds nothing. Use it to keep artifacts on purpose.

An artifact that is only on a few electrodes is not removed from their bands,
unless one of them is a reference. The summary of a run counts these. Look at
some with `LFPBandV2.plot_example(electrode, left_in=True)`, because large sharp
waves and dentate spikes are counted as well. If they are artifacts, leave the
electrode out: a jump on one electrode can look like a ripple.

**Bursts of muscle activity**, such as chewing, are a problem. They have power
between 150 and 250 Hz, so they can look like ripples. In simulated recordings
with `mad_default`:

- **Small bursts**, no larger than the rest of the LFP, were never found, and
    each made a false ripple.
- **Large bursts** were nearly always found, but not always whole. Their weak
    beginning or end can stay in the valid times and look like a ripple. This
    happened to 24 of 200 bursts, in 22 of 40 recordings.

So look at the ripples you detect beside artifacts, or while the animal chews or
grooms.

In a small group, a few electrodes are enough. `mad_default` needs one electrode
in a group of up to 3, and two in a group of 4 to 7.

**It can mark real ripples as artifacts.** We ran it on one epoch from each of
14 animals, with 14 to 56 electrodes, and counted the ripples that overlap a
marked time. Ripples were detected without a limit on running speed.

| Parameters                                   | Median animal | Range      |
| -------------------------------------------- | ------------- | ---------- |
| `mad_default`                                | 3%            | 0 to 21%   |
| The same, with 15% of the electrodes         | 6%            | 0 to 48%   |
| The same, with 10% of the electrodes (as v1) | 9%            | 0.3 to 66% |

A likely reason is where the electrodes are. Sharp waves are largest in the
stratum radiatum, and dentate spikes in the dentate gyrus, so a few electrodes
there can pass the threshold together. In 12 simulated recordings with 2 of 16
electrodes in the dentate gyrus, 10% of the electrodes removed every dentate
spike, and 25% removed none.

In the animal with 21%, most of the marked events that we looked at seemed to be
movement artifacts. A higher proportion also misses more artifacts. In one
recording, every electrode had sharp pulses for 9 s. `mad_default` left part of
them in, and with them about 17 false ripples; with 15% it was about 6. So look
at some examples with `LFPBandV2.plot_example` before you trust it.

### Bands

- `theta_5_11`: keeps 5 to 11 Hz, removes below 4 Hz and above 12 Hz.
- `ripple_150_250`: keeps 150 to 250 Hz, removes below 140 Hz and above 260 Hz.
    You can use it to look at the ripple band, but not to detect ripples.

Both keep the sampling rate of the LFP. Valid stretches shorter than 0.2 s are
left out for ripple, and shorter than 1 s for theta and the LFP.

## Examples

`run` is what `run_lfp_v2` returned.

**Look at the artifacts that were removed.** The times are in seconds.

```python
from spyglass.lfp.v2 import LFPArtifactDetection

artifacts = LFPArtifactDetection & run.artifact_key
for start, stop in artifacts.fetch1("artifact_times")[:5]:
    fig = run.band("ripple_150_250").plot_example(start=start - 1)
```

`LFPArtifactDetection.Electrode` has the artifacts of each electrode, also those
that were not removed.

**Theta phase of spikes.** Take the nearest sample, because phase jumps from 2
pi to 0. Spikes outside the valid times get `NaN`.

```python
theta = run.band("theta_5_11")
rate = theta.fetch1("lfp_band_sampling_rate")
phase = theta.compute_signal_phase()
spike_phase = phase.reindex(spike_times, method="nearest", tolerance=1 / rate)
```

## Limits

The filters were compared with version 1 on one epoch from each of 14 animals,
and the artifact detection was run on the same epochs. The tables and
`run_lfp_v2` were run on simulated recordings, a short test file and one real
recording.

### Only lowpass for the LFP, and only bandpass for bands

`LFPParams` describes a lowpass filter, and `LFPBandParams` a bandpass filter
with all four frequencies above 0. Version 1 takes any filter in
`FirFilterParameters`, such as a highpass, a 60 Hz notch or a band from 0 to 4
Hz. Use version 1 for those, or filter the dataframe of an `LFPV2` yourself.

### Artifact times that you found yourself

Version 2 only removes artifacts that it found itself. You cannot give it other
times, such as those of stimulation pulses. You can leave them out of your
target interval, but the filter still reads them, so leave out some time on each
side too. How much depends on their size. For an artifact of 5 mV and 200 ms,
this much of it is left:

| Parameters       | Right beside it | After one edge margin | Nothing left after |
| ---------------- | --------------- | --------------------- | ------------------ |
| `theta_5_11`     | 1100 uV         | 66 uV                 | 2.7 s              |
| `ripple_150_250` | 880 uV          | 35 uV                 | 0.27 s             |

### References marked as bad

An electrode marked as bad in `Electrode` cannot be a reference. Version 1
accepts one.

### Timestamps that go backwards

If the timestamps of the raw data go back anywhere in the file, making an
`LFPV2` raises an error, also for an interval that is far from that step. After
it, the same time can occur twice, so an interval no longer says which samples
you mean. Correct the timestamps in the file first.

### Files on another computer

Each new LFP or band copies a part of the raw file, so the raw file must be on
your computer to make one. Results that are stored can be read without it. If
the file of an LFP is missing, it is read from Kachery, DANDI or your shared
store, if one of them has it.

### Ripples

Version 2 bands cannot be used for ripple detection yet, and version 1 bands
(`LFPBandV1`) cannot be made from an `LFPV2`. For ripples, make both the LFP and
the band with version 1. Version 1 therefore stays installable until ripple
detection can use version 2 bands. This is an exception to the
[version support policy](./Merge.md#version-support-policy).

Version 1 can make false ripples beside a gap in the raw data. In 14 animals, it
did so at 13% of the 10 ms gaps and 2% of the shorter ones that we cut into real
recordings. To list the ripples of a stored result that lie near a gap:

```python
import numpy as np
from spyglass.common import IntervalList
from spyglass.ripple.v1.ripple import RippleTimesV1

ripples = (RippleTimesV1 & ripple_key).fetch1_dataframe()
raw_times = (
    IntervalList
    & {
        "nwb_file_name": ripple_key["nwb_file_name"],
        "interval_list_name": "raw data valid times",
    }
).fetch1("valid_times")
gaps = np.column_stack([raw_times[:-1, 1], raw_times[1:, 0]])

near_s = 0.06
is_near = [
    np.any((start <= gaps[:, 1] + near_s) & (stop >= gaps[:, 0] - near_s))
    for start, stop in zip(ripples.start_time, ripples.end_time)
]
ripples[is_near]
```

Most of these are probably real: in the results we have stored, 10% of the gaps
have a ripple this near, and about 8% would by chance. Look at them, or leave
them out if your analysis depends on single ripples. Nothing changes in stored
version 1 results.

### Sharing a database

`LFPOutput` has a new part table, `LFPV2`. Once it exists in a database,
everyone who uses that database must upgrade Spyglass, because older versions
have no code for it.

An admin has to upgrade first and import `spyglass.lfp.v2.lfp_band` once, to
declare the new tables. Until then, `import spyglass.lfp` fails for users who
cannot
[declare tables in shared schemas](../ForDevelopers/Management.md#declaring-tables-in-shared-schemas).
So do `insert_sessions` and ripple detection, which import it.

### Finding an LFP in `LFPOutput`

Restrict `LFPOutput` by `merge_id`. If a version 1 and a version 2 LFP have the
same electrode group and interval, their shared names fit both, and a lookup by
those names raises an error or finds two LFPs. You get the `merge_id` from
`run.lfp_merge_id`, from `find_lfp_results`, or from the part table:

```python
merge_id = (LFPOutput.LFPV2 & lfp_key).fetch1("merge_id")
```

### LFP from other sources

The artifact and band tables also accept an LFP that was imported from the NWB
file or made with version 1. `run_lfp_v2` does not. LFP from `CommonLFP` is not
supported.

- **Imported LFP** is not in `LFPOutput` until you register it:

    ```python
    from spyglass.lfp import ImportedLFP, LFPOutput

    key = (ImportedLFP & {"nwb_file_name": nwb_file_name}).fetch1("KEY")
    LFPOutput.insert1(key, part_name="ImportedLFP")
    ```

- **`LFPV1`** is wrong beside each gap in the raw data. Its timestamps do not
    show the shortest gaps, but its valid times do, so version 2 uses both. A
    band then leaves out its margin beside every gap. In 40 simulated recordings
    the error beyond the margin was at most 0.2 standard deviations of the
    ripple band. If someone edited the valid times of the LFP, short gaps can go
    unnoticed.

### Changing things after a result was made

- **Times of a target interval.** An LFP and a band both store the times they
    were made for, so they stay the same if you edit the interval in
    `IntervalList`. `run_lfp_v2` and the `insert_selection` methods then refuse
    to reuse them. Give new times a new name.
- **Electrodes of an LFP electrode group.** If you add electrodes to a group
    after you made an LFP from it, the LFP keeps the electrodes it was made
    with, which are stored with it, and is not reused. Make a new group.
- **Electrodes and references of a band electrode group.** `create_group`
    refuses to change a group. A band stores the references it was made with. If
    someone edits the rows of `LFPBandElectrodeGroup.Electrode` by hand, the
    band is not reused. Make a new group.

### Deleting LFPs of both versions at once

If a session has LFPs of version 1 and version 2, deleting the session, its raw
file or an electrode group that both use leaves an entry in `LFPOutput` without
its LFP. When you make that LFP again, with either version, an error tells you
so and gives the command that deletes the entry.
