# AIS coverage and correct attribution of an unreported source

## Decision rule set before generating scenes

Version 1, 19 December 2026. This is a local, prospective simulation protocol.
The numeric criteria are design choices for this demonstration. They are not
sponsor requirements or estimates of real sensor performance.

- The unit is one scene. The agent can name one acoustic peak or remain silent.
  A correct detection requires an above-threshold peak within one cell of the
  unreported source and closer in angle to that source than to any other
  emitter. An alert on another source is a miss. Any alert on an all-reporting
  scene is a false alarm, including when the receiver lost a report.
- Fix the empirical false-alarm rate at 5% separately for every seed, arm and
  feed condition. In 2,000 independent calibration nulls set the cutoff halfway
  between the 100th and 101st largest scene scores. Use strict exceedance.
  Check the frozen cutoff on another 2,000 independent null scenes and on the
  positive scenes. Never use positive scenes to choose a cutoff.
- The primary comparison uses 0 dB received signal-to-noise ratio (SNR),
  15 s report age and 25 m coordinate error SD per axis. AIS passes if the
  simultaneous lower bound on its paired correct-detection gain is at least
  **5 percentage points at 90%, 95% and 100% coverage**, and both arms pass
  the false-alarm check at each of these settings. Require at least one more
  correct detection per 20 positive scenes while allowing up to one report
  in ten to be lost. The two other SNRs are secondary.
- For each SNR report the lowest tested coverage that passes the same rule
  at that point and every higher grid point. Also report the analogous
  statistical threshold using a lower bound strictly above zero. Report
  "none" when no tested level qualifies. Do not interpolate these decisions.
- The false-alarm check requires a mean held-out rate of 4.5% through 5.5%
  per arm at a given setting. Mark any setting outside that range ineligible.
  Exactly 100 calibration false alarms per arm per seed and equality of
  scores, choices and cutoffs at zero coverage are mandatory integrity checks.
  Stop on an integrity failure. Do not change the rule after viewing results.
- Use paired differences of seed-level percentages. The one-sided simultaneous
  95% lower bound is mean minus t(1 - 0.05/60, 63 df) times the paired sample
  SD divided by 8. This Bonferroni correction covers all 20 nonzero coverage
  levels at three SNRs. The difference is exactly zero for the identical
  inputs at 0%. Use the same critical value for upper bounds on negative
  effects as a separate, descriptive family. Bands in the figure show the
  pointwise 5th to 95th percentiles of the 64 seed rates, with linear quantiles.
  They show run-to-run spread, not confidence limits for a real deployment.
- Show the full coverage domain. Mark *all* exact equalities of the mean
  curves and all sign changes, using straight lines between adjacent measured
  values only for descriptive crossings. Identify the forced equality at 0%.
  A crossing alone does not constitute a pass.

## Simulation and controls

Use 64 independent NumPy PCG64 streams indexed 0 through 63, from
SeedSequence([20261219, index]). Per seed generate five independent groups
of 2,000 scenes, ordered as calibration null, check null and positive scenes
at -6, 0 and +6 dB. Total 640,000 distinct scenes, comprising 256,000 nulls
and 384,000 positives. Reuse each scene across arms and feed conditions.
The same null groups apply to all SNRs. Replays are not additional scenes.

Draw 2 to 5 reporting vessels uniformly by count. Independent bearings are
uniform on the circle and locations uniform in area in a 1 to 3 km annulus.
In a positive scene add one independent, acoustically emitting source
that never transmits AIS. Both classes have the same distribution of
reporting vessels. There are no target flags, source counts, true positions
or SNR labels in the agent inputs. Report losses apply only to the feed.
A null contains only transmitters even when the feed is incomplete.

Simulate a circular power map with 72 cells at 5 degree spacing and unit
ambient noise power. Each vessel has a power level uniform from -6 to +6 dB
above the ambient reference at 1 km. Divide its linear power by squared range
in km. Set the additional source's on-axis received power to 10^(SNR/10)
relative to ambient noise, excluding other vessels. Spread each peak with
a Gaussian power response of one cell SD. Add powers incoherently to the
unit floor. Multiply each cell independently by a Gamma random variable
with shape 16 and scale 1/16, representing a mean of 16 independent power
looks. These are synthetic measurements with idealized directional resolution.
No waveform, real array, vessel signature, hydrophone data or AIS track is used.

For each transmitter draw one fixed uniform variate. Deliver its report at
coverage c if the variate is below c. This gives nested feeds for c = 0%,
5%, ..., 100%. Coverage means the probability of receiving a usable report
from a transmitter, not the percentage of all sources that transmit.
Generate stale reports by backtracking each vessel at constant velocity,
with speed uniform from 2 to 8 m/s and an independent uniform heading.
Add independent centered Gaussian errors to the two coordinates.
Compute the bearing from the resulting reported position.

Use one agent in both arms. It sees only a power map and the bearings of
delivered reports. Each report explains the strongest local maximum within
1.5 cells of it, if any. Multiple reports may explain the same peak.
Choose the strongest remaining local maximum. No remaining peak means
silence. The acoustic arm runs this same function with the feed removed.
The detector does not know the number of reporting vessels, actual coverage
or the true source locations. Calibration cutoffs are condition-specific
to compare ROC operating points at equal false-alarm rates.

At 90% coverage repeat the analysis at ages 0, 15, 30, 60 and 120 s holding
coordinate SD at 25 m. Separately vary coordinate SD over 0, 25, 50, 100
and 200 m at age 15 s. Rotate every received bearing by 180 degrees at the
reference setting as a count-preserving alignment control. These sensitivity
checks are descriptive. Reuse the same random errors and dropouts. None of
these extra cases can rescue a failed primary comparison.
