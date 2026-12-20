"""Synthetic observations, masked report feeds and a common association rule."""
import numpy as np

ROOT_SEED = 20261219
SEEDS = 64
N = 2000
FAR_N = 100
BINS = 72
SNRS = (-6, 0, 6)
COVER = list(range(0, 101, 5))
AGE = (0, 15, 30, 60, 120)
ERROR = (0, 25, 50, 100, 200)
# One column per distinct feed. Reuse the primary 90% column in the sweeps.
CONDITIONS = ([('coverage', c, 15, 25) for c in COVER] +
              [('age', 90, t, 25) for t in AGE if t != 15] +
              [('error', 90, 15, e) for e in ERROR if e != 25] +
              [('rotated', 90, 15, 25)])
TAU = 2.0*np.pi
BASE = ('coverage', 90, 15, 25)


def distance(a, b):
    """Circular distance in cell units for two locations in [0, BINS)."""
    d = np.abs(a - b)
    return np.minimum(d, BINS - d)


def scenes(rng, snr):
    # Source slots are masked before acoustic summation and report delivery.
    k = rng.integers(2, 6, size=N)
    shape = (N, 5)
    active = np.arange(5)[None, :] < k[:, None]
    angle = rng.uniform(0, TAU, shape)
    radius = np.sqrt(rng.uniform(1, 9, shape))
    bearing = angle * (BINS / TAU)
    power = 10.0**(rng.uniform(-6, 6, shape)/10) / radius**2
    centers = np.arange(BINS)[None, :]
    mean = np.ones((N, BINS))
    for i in range(shape[1]):
        d = distance(centers, bearing[:, i:i+1])
        mean += (power[:, i] * active[:, i])[:, None] * np.exp(-0.5*d**2)
    target = None
    if snr is not None:
        target = rng.uniform(0, BINS, N)
        d = distance(centers, target[:, None])
        mean += 10.0**(snr/10.0) * np.exp(-0.5*d**2)
    acoustic = mean * rng.gamma(16.0, 1.0/16.0, mean.shape)

    xy = 1000.0 * radius * np.exp(1j*angle)
    v = rng.uniform(2, 8, shape) * np.exp(1j*rng.uniform(0, TAU, shape))
    z = rng.normal(size=shape) + 1j*rng.normal(size=shape)
    receive = rng.random(shape)
    feeds = np.full((N, len(CONDITIONS), 5), np.nan)
    for j, (kind, c, age, sd) in enumerate(CONDITIONS):
        reported = xy - age*v + sd*z
        direction = np.angle(reported) * (BINS/TAU)
        if kind == 'rotated':
            direction += BINS/2
        feeds[:, j, :] = np.where(active & (receive < c/100), direction % BINS, np.nan)
    # Only the scoring routine receives the reference positions.
    return acoustic, feeds, (target, bearing, active)


def agent(acoustic, reports):
    """One score and one chosen peak per scene and feed. NaN means no report."""
    n, m, _ = reports.shape
    maxima = ((acoustic > np.roll(acoustic, 1, axis=1)) &
              (acoustic > np.roll(acoustic, -1, axis=1)))
    peaks = np.where(maxima, acoustic, -np.inf)
    # Three neighboring centers span the fixed +/-1.5 cell gate.
    near = np.floor(np.nan_to_num(reports, nan=0.) + 0.5).astype(np.int32)
    neighbors = (near[..., None] + np.array([-1, 0, 1], dtype=np.int32)) % BINS
    local = peaks[np.arange(n)[:, None, None, None], neighbors]
    j = local.argmax(axis=-1)
    match = np.take_along_axis(neighbors, j[..., None], axis=-1)[..., 0]
    valid = np.isfinite(reports) & np.isfinite(local.max(axis=-1))
    eligible = np.broadcast_to(peaks[:, None, :], (n, m, BINS)).copy()
    rows, cols, slots = np.nonzero(valid)
    eligible[rows, cols, match[rows, cols, slots]] = -np.inf
    choices = eligible.argmax(axis=2)
    scores = np.take_along_axis(eligible, choices[:, :, None], axis=-1)[:, :, 0]
    return scores, np.where(np.isfinite(scores), choices, -1)


def trial(rng, snr=None):
    acoustic, feeds, truth = scenes(rng, snr)
    # Omit the whole feed using the same code path. No source labels enter agent().
    audio = agent(acoustic, np.full((N, 1, 5), np.nan))
    fused = agent(acoustic, feeds)
    if not all(np.array_equal(a[:, 0], f[:, 0]) for a, f in zip(audio, fused)):
        raise ValueError('Arms differ with no delivered reports')
    if not np.all(np.diff(np.isfinite(feeds[:, :len(COVER)]).sum(axis=2), axis=1) >= 0):
        raise ValueError('Delivery masks are not nested')
    scores, choices = [np.concatenate(cols, axis=1) for cols in zip(audio, fused)]
    target, bearings, active = truth
    delivered = np.isfinite(feeds).sum(axis=(0, 2))
    correct = None
    if target is not None:
        d = distance(choices, target[:, None])
        correct = (choices >= 0) & (d <= 1.0)
        for j in range(active.shape[1]):
            correct &= (~active[:, j:j+1] | (d < distance(choices, bearings[:, j:j+1])))
    return scores, correct, delivered, int(active.sum())


def one_seed(seed):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([ROOT_SEED, seed])))
    cal, _, ncal, tcal = trial(rng)
    rank = N-FAR_N
    vals = np.partition(cal, (rank-1, rank), axis=0)
    cutoff = 0.5*(vals[rank-1]+vals[rank])
    if not (np.isfinite(cutoff).all() and cutoff[0] == cutoff[1] and
            np.all((cal > cutoff).sum(axis=0) == FAR_N)):
        raise ValueError('Cutoff integrity check failed')
    check, _, ncheck, tcheck = trial(rng)
    false = (check > cutoff).sum(axis=0)
    records = []
    for snr in SNRS:
        score, correct, npos, tpos = trial(rng, snr)
        alerted = score > cutoff
        hits = (alerted & correct).sum(axis=0)
        wrong = (alerted & ~correct).sum(axis=0)
        for j, (kind, c, age, sd) in enumerate(CONDITIONS):
            row = dict(seed=seed, sweep=kind, coverage_pct=c, age_s=age,
                       position_sd_m=sd, snr_db=snr, n_cal_null=N, n_test_null=N,
                       n_positive=N, cal_false_each=FAR_N, cal_emissions=tcal,
                       test_null_emissions=tcheck, positive_emissions=tpos,
                       cal_reports=ncal[j], test_null_reports=ncheck[j],
                       positive_reports=npos[j])
            for arm, i in (('audio', 0), ('fused', j+1)):
                row.update({arm+'_cutoff': cutoff[i], arm+'_test_false': false[i],
                            arm+'_hit': hits[i], arm+'_wrong_alert': wrong[i],
                            arm+'_no_alert': N-hits[i]-wrong[i]})
            records.append(row)
    return records
