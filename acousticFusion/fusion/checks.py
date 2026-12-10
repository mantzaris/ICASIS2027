"""Analytical and synthetic CUDA checks for the signal, input restrictions and fitted distributions."""
import torch
from plan.fusion_kernels import require_ada, self_test
from .models import Diffusion, Flow, model
from .sampling import generator_for, predict_rows, wis


def numerical_checks():
    torch.cuda.manual_seed(17)
    self_test()
    device = require_ada()
    gen = generator_for("numerical-checks")
    flow = Flow(7,32)
    with torch.no_grad():
        for layer in flow.layers:
            layer[-1].weight.normal_(std=.025,generator=gen)
    context = torch.randn((128,7),device=device,generator=gen)
    base = torch.randn((128,2),device=device,generator=gen)*2
    base[:2] = torch.tensor([[-6,6],[5,-5]],device=device)
    transformed, logdet = flow.transform(base,context)
    recovered, reverse = flow.transform(transformed,context,True)
    torch.testing.assert_close(recovered,base,atol=2e-4,rtol=2e-4)
    torch.testing.assert_close(logdet,-reverse,atol=3e-4,rtol=3e-4)
    (-flow.log_prob(base,context).mean()).backward()
    if any(p.grad is None or not p.grad.is_cuda or not p.grad.isfinite().all() for p in flow.parameters()):
        raise ValueError("Invalid flow gradients")
    point = torch.ones((2,2,7),device=device)
    torch.testing.assert_close(wis(point,point[...,0]), torch.zeros((2,2),device=device,dtype=torch.float64))
    assert (wis(point,point[...,0]+2)>0).all() and (wis(point,point[...,0]-2)>0).all()
    # Parseval including the one-sided DC/Nyquist correction, for a tapered frame.
    from plan.fusion_kernels import PortiaBands
    bands = PortiaBands()
    t = torch.arange(96000,device=device,dtype=torch.float64)/32000
    outside = .1*torch.sin(2*torch.pi*500*t)
    assert (bands(outside[None]) < -110).all()
    x = torch.randn((32000,),device=device,dtype=torch.float64,generator=gen)
    frame = (x-x.mean())*bands.window
    power = torch.fft.rfft(frame).abs().square()
    torch.testing.assert_close((2*power.sum()-power[0]-power[-1])/len(frame),frame.square().sum())

    # Check the row-shared projections against the ordinary neural network evaluation.
    with torch.no_grad():
        ctx = context[:9]
        noise = torch.randn((9, 39, 2), device=device, generator=gen)
        expanded = ctx[:, None, :].expand(-1, noise.shape[1], -1)
        torch.testing.assert_close(flow.sample_rows(ctx, noise), flow.sample(expanded, noise),
                                   rtol=2e-5, atol=2e-5)
        diffusion = Diffusion(ctx.shape[-1], 32)
        torch.testing.assert_close(diffusion.sample_rows(ctx, noise), diffusion.sample(expanded, noise),
                                   rtol=2e-5, atol=3e-3)
        for name in ("audio_flow", "direct", "student", "diffusion"):
            network = model(name, ctx.shape[-1], 32)
            args = (network, ctx, torch.zeros_like(ctx[:, :2]), torch.ones_like(ctx[:, :2]),
                    torch.zeros_like(ctx[0, :2]), [f"check-{i}" for i in range(len(ctx))], 17, 257)
            q, prob = predict_rows(*args, chunk=64)
            q2, p2 = predict_rows(*args, chunk=128)
            torch.testing.assert_close(q, q2, rtol=5e-5, atol=3e-3)
            torch.testing.assert_close(prob, p2, rtol=0, atol=1/257)
            if not (q.isfinite().all() and (q[..., 1:] >= q[..., :-1]).all() and
                    ((prob >= 0) & (prob <= 1)).all()):
                raise AssertionError(f"Invalid CUDA prediction from {name}")

    check_training_design()


def check_training_design():
    from .design import design, grouped_weights, prepare_states
    from .train import loss_at

    device = require_ada()
    generator = generator_for("design-check")
    n = 48
    levels = torch.randn((n, 4, 2), generator=generator, device=device)-55.
    labels = torch.randn((n, 2), generator=generator, device=device)-55.
    present = torch.rand((n, 5, 7), generator=generator, device=device)>.6
    distance = torch.rand((n, 5, 7), generator=generator, device=device)
    distance[~present] = float("nan")
    distance[::3, :, 1] = float("nan")
    panel = torch.cat((present.sum(-1, keepdim=True).float(), distance, present.float()), -1)
    rows = torch.arange(n, device=device)
    data = {"ids": [str(i) for i in range(n)], "days": [str(i//8) for i in range(n)],
            "blocks": [str(i//4) for i in range(n)], "levels": levels, "panels": panel,
            "times": (rows[:,None]*600+torch.tensor([1,62,121,181,485],device=device))*10**9,
            "orders": torch.arange(4, device=device).expand(n,4,4)}
    weights = grouped_weights(data["days"], data["blocks"])
    torch.testing.assert_close(weights, torch.full_like(weights, 1/n))
    state, folds, membership = prepare_states(data, labels)
    budget = torch.ones_like(rows)
    no_outage = torch.zeros_like(rows, dtype=torch.bool)
    for arm in ("audio_flow", "ais_flow", "direct", "student", "fused_flow", "unadjusted_flow", "diffusion"):
        X, anchor, scale, _ = design(data, rows, budget, 0, no_outage, arm, state)
        net = model(arm, X.shape[-1], 32)
        opt = torch.optim.AdamW(net.parameters(), lr=.001, fused=True)
        loss = loss_at(net, X, labels, anchor, scale, state["threshold"], generator, .001)
        loss.backward()
        if not loss.is_cuda or any(p.grad is None or not p.grad.is_cuda or not p.grad.isfinite().all()
                                   for p in net.parameters()):
            raise ValueError(f"Nonfinite or misplaced {arm} gradients")
        opt.step()
        for item in opt.state.values():
            if any(torch.is_tensor(v) and not v.is_cuda for v in item.values()):
                raise ValueError("A numerical optimizer state left the Ada")
    def source_fields(panel, hidden):
        value = dict(data, panels=panel)
        return design(value, rows, budget, 0, hidden, "fused_flow", state)[:3]
    outage = ~no_outage
    for left,right in zip(source_fields(panel, outage), source_fields(panel.flip(0), outage)):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    mass = weights.cumsum(0)
    last = levels[:, 0]
    q, prob = predict_rows(None, labels, labels, torch.ones_like(labels), state["threshold"], data["ids"],
                           17, 257, persistence={"1": (labels-last, mass/mass[-1])}, last=last)
    if not (q.isfinite().all() and prob.isfinite().all()):
        raise ValueError("Invalid paired empirical persistence samples")
    if not (membership.unique().numel()==3 and len(folds)==3):
        raise ValueError("Missing a training-date cross-fit")
