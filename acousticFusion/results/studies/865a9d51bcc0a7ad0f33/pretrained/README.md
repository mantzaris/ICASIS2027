# Valencia feature tensors and training checkpoints

These PyTorch files belong to study `865a9d51bcc0a7ad0f33`. An ordinary Git clone includes them. Each tensor file has a SHA-256 sidecar used by the loader. From this directory, run `sha256sum -c SHA256SUMS` to check all 65 files without a GPU. The [validation lock](../validation-lock.json) separately identifies the submitted fits, trained preprocessing, persistence baseline, settings and seeds.

| Files | Contents |
| --- | --- |
| `features/{train,validation,test}/inputs.pt` | Target IDs in frozen order, UTC dates, ten-minute blocks, nanosecond timestamps (N × 5), AIS panels (N × 5 × 15), nested sampling orders (N × 4 masks × 4 slots), and earlier acoustic levels (N × 4 × 2). The fifth timestamp and AIS panel describe the target time. |
| `features/{train,validation,test}/labels.pt` | Matching IDs and two target levels at 63 and 125 Hz in dB re full scale. There are 2,125 training, 654 validation and 741 held-out targets. |
| `training-state.pt` | The original preprocessing fit on all training dates, including standardization, ridge coefficients and the two joint-event thresholds. |
| `crossfit.pt` | Three training-fold preprocessing states, fold membership and ordered training IDs. These states were held in memory during the study. We reconstructed them on the original Ada from the released training tensors with `fusion.design.prepare_states`. The same reconstruction reproduced every tensor in the stored all-training state exactly. |
| `persistence.pt` | Per-budget weighted training residuals and their cumulative mass for the persistence baseline. |
| `fits/<arm>-<seed>-<setting>/fit.pt` | Best-validation network weights, architecture input width, seed, setting and validation scores for all 28 runs. These comprise 21 selected fits and seven alternate seed-17 tuning candidates. |
| `fits/<arm>-<seed>-<setting>/last.pt` | Final network parameters, fused AdamW parameter groups, step counters and both moment tensors, optimizer sampling generator state, epoch index, best-validation weights and WIS, stale count and full epoch history. |

Except for `crossfit.pt`, the tensors are byte-for-byte copies of the original saved files. For each fit the `best_state` in `last.pt` matches the network in `fit.pt`. Each final checkpoint reached the original patience of ten epochs. Continuing its optimizer requires an explicit change to that stopping rule. Epoch indices in `last.pt` start at zero, while history entries count from one. The [epoch histories](../optimization-epochs.json) cover all 28 runs.

The original trainer overwrote `last.pt` once per completed epoch. It retained optimizer moments and the explicit CUDA sampling generator **at the final epoch only**. It did not persist a best-epoch optimizer, intermediate optimizer snapshots, or process-wide Python, NumPy, CPU or CUDA RNG states. The original architectures drew minibatches, budgets, missing panels and training diffusion noise from the saved generator. Initialization used the optimization seed, and prediction reconstructs a separate seed per target. For a best-epoch or intermediate optimizer, the [epoch replay recipe](../../../../EXPERIMENTS.md#recreate-an-earlier-epochs-optimizer) runs the original base model and settings up to the requested epoch. Starting a new optimizer at the best weights is a distinct fine-tuning experiment.

## Load a split or state directly

Save the following as a script in `acousticFusion/` and launch it from there with `python plan/on_ada.py your_script.py`. Select your GPU first as described in the [collaborator guide](../../../../COLLABORATOR.md). Paths below start at the project root.

```python
from pathlib import Path
from fusion.train import inputs
from fusion.storage import tensor_load
from plan.fusion_kernels import require_ada

release = Path("results/studies/865a9d51bcc0a7ad0f33/pretrained")
device = require_ada()
train, y_train = inputs(release, "train", outcomes=True)
valid, y_valid = inputs(release, "validation", outcomes=True)
test = inputs(release, "test")  # Predict first. Load test labels separately for scoring.
final = tensor_load(release / "fits/fused_flow-17-32/last.pt", device)
folds = tensor_load(release / "crossfit.pt", device)
assert folds["ids"] == train["ids"]
print(y_train.shape, y_valid.shape, len(test["ids"]), final["epoch"] + 1)
```

Once forecasts are saved, load observations for scoring with `test, y_test = inputs(release, "test", outcomes=True)`. This checks the ordering of the 741 target IDs before returning their paired levels.

`tensor_load` checks the sidecar and uses `weights_only=True` with an explicit destination device. The input builder checks label IDs against the split before returning outcomes. [Original frozen cohort and sampling orders](../../../cohort/frozen.json)
