# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import copy
import io
import math

import pytest
import torch

from src.utils.flat_parameters import FlatParameters
from src.utils.optimizers import MuonAdamW, muon_adamw_kwargs, orthogonalize
from tests.test_flat_parameters import FirstFrameModel


def conv_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(8, 3, 1))


def train(model, optimizer, steps, start=0):
    losses = []
    for step in range(start, start + steps):
        g = torch.Generator().manual_seed(step)
        x = torch.randn(4, 3, 8, 8, generator=g)
        loss = (model(x) - x.flip(1)).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def test_vector_parameters_follow_adamw():
    torch.manual_seed(0)
    bias = torch.nn.Parameter(torch.randn(16))
    reference = torch.nn.Parameter(bias.detach().clone())
    optimizer = MuonAdamW([bias], lr=1e-2, weight_decay=0.1)
    adamw = torch.optim.AdamW([reference], lr=1e-2, weight_decay=0.1)
    for step in range(5):
        grad = torch.randn(16, generator=torch.Generator().manual_seed(step))
        bias.grad, reference.grad = grad.clone(), grad.clone()
        optimizer.step()
        adamw.step()
    torch.testing.assert_close(bias, reference)


@pytest.mark.parametrize("shape", [(2, 4), (4, 2)])
def test_matrix_update_follows_muon_in_closed_form(shape):
    """A gradient with equal singular values (a multiple of g = eye) keeps them equal through the Newton-Schulz
    iteration, so its orthogonalization is phi * g with phi from the scalar quintic. The second gradient makes the
    Nesterov update and the momentum point in opposite directions."""
    lr, weight_decay, momentum = 0.1, 0.01, 0.95
    g = torch.eye(*shape)
    phi = 1 / math.sqrt(min(shape))
    for _ in range(5):
        phi = 3.4445 * phi - 4.7750 * phi**3 + 2.0315 * phi**5
    weight = torch.nn.Parameter(torch.ones(shape))
    optimizer = MuonAdamW([weight], lr=lr, weight_decay=weight_decay, momentum=momentum)
    expected, buffer = torch.ones(shape), torch.zeros(shape)
    for scale in (1.0, -0.7):
        weight.grad = scale * g
        optimizer.step()
        buffer = momentum * buffer + (1 - momentum) * scale * g
        direction = math.copysign(1, (1 - momentum) * scale + momentum * buffer[0, 0].item())
        expected = expected * (1 - lr * weight_decay) - lr * 0.2 * math.sqrt(max(shape)) * phi * direction * g
        torch.testing.assert_close(weight.detach(), expected)
        torch.testing.assert_close(optimizer.state[weight]["momentum_buffer"], buffer)


def test_muon_continues_from_adamw_state():
    """An AdamW stage followed by a Muon stage: momentum from AdamW's first moment, AdamW continues for vectors."""
    model = conv_model()
    adamw = torch.optim.AdamW(model.parameters(), lr=1e-2)
    train(model, adamw, 3)
    saved = io.BytesIO()
    torch.save(adamw.state_dict(), saved)
    reference = copy.deepcopy(model)
    reference_adamw = torch.optim.AdamW(reference.parameters(), lr=1e-2)
    reference_adamw.load_state_dict(adamw.state_dict())

    muon = MuonAdamW(model.parameters(), lr=1e-2)
    muon.load_state_dict(torch.load(io.BytesIO(saved.getvalue()), weights_only=True))
    for p in model.parameters():
        if p.ndim > 1:
            torch.testing.assert_close(muon.state[p]["momentum_buffer"], adamw.state[p]["exp_avg"])
    train(model, muon, 1, start=3)
    train(reference, reference_adamw, 1, start=3)
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        if p.ndim == 1:
            torch.testing.assert_close(p, q)
        else:
            assert not torch.allclose(p, q)


def _train_step(model, optimizer, x, first):
    optimizer.zero_grad()
    model(x, first).square().mean().backward()
    optimizer.step()


@pytest.mark.parametrize(
    "cuda_graph",
    [
        False,
        pytest.param(True, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need CUDA")),
    ],
)
def test_flat_parameters_match_eager_muon(cuda_graph):
    """Muon over FlatParameters, with or without a CUDA graph, equals eager per-parameter Muon, also for flat tensors
    without gradients and after a learning rate change; checkpoints convert both ways."""
    device = "cuda" if cuda_graph else "cpu"
    torch.manual_seed(0)
    x = torch.rand(2, 3, 6, 6, device=device)
    reference = FirstFrameModel().to(device)
    flat = FlatParameters(copy.deepcopy(reference))
    per_param = MuonAdamW(reference.parameters(), lr=1e-2)
    flat_muon = MuonAdamW(flat.flats.parameters(), lr=1e-2, cuda_graph=cuda_graph, flat_views=flat.flat_views())
    for step in range(5):
        if step == 3:
            for optimizer in (per_param, flat_muon):
                optimizer.param_groups[0]["lr"] = 5e-3
        _train_step(reference, per_param, x, step == 0)
        _train_step(flat, flat_muon, x, step == 0)
    torch.testing.assert_close(flat.module.state_dict(), reference.state_dict())

    unflat = copy.deepcopy(reference)
    unflat_muon = MuonAdamW(unflat.parameters(), lr=1e-2)
    unflat_muon.load_state_dict(flat.unflatten_optimizer_state(flat_muon.state_dict()))
    # the flat state's AdamW moments of the matrices would go stale in the eager layout
    assert all(set(unflat_muon.state[p]) == {"momentum_buffer"} for p in unflat.parameters() if p.ndim > 1)
    reflat = FlatParameters(copy.deepcopy(reference))
    reflat_muon = MuonAdamW(reflat.flats.parameters(), lr=1e-2, cuda_graph=cuda_graph, flat_views=reflat.flat_views())
    reflat_muon.load_state_dict(reflat.flatten_optimizer_state(per_param.state_dict()))
    for _ in range(2):
        for model, optimizer in ((reference, per_param), (unflat, unflat_muon), (reflat, reflat_muon)):
            _train_step(model, optimizer, x, False)
    torch.testing.assert_close(unflat.state_dict(), reference.state_dict())
    torch.testing.assert_close(reflat.module.state_dict(), reference.state_dict())


@pytest.mark.parametrize(("dtype", "atol"), [(torch.bfloat16, 0.02), (torch.float16, 0.003)])
def test_low_precision_newton_schulz_follows_float32(dtype, atol):
    # gradient-sized entries, which float16 flushes to zero unless the stack is normalized first
    stack = torch.randn(4, 16, 72, generator=torch.Generator().manual_seed(0)) * 1e-6
    torch.testing.assert_close(orthogonalize(stack, dtype=dtype), orthogonalize(stack), atol=atol, rtol=0)


def test_rejects_float16_parameters_and_unrouted_groups():
    """A float16 AdamW update can divide by a second moment and eps that both underflow to 0; groups added after
    construction are not covered by the routing arguments of flat parameters or muon_scope "conv"."""
    with pytest.raises(ValueError, match="float16 parameters"):
        MuonAdamW(torch.nn.Linear(4, 4).half().parameters())
    model = TableModel()
    optimizer = MuonAdamW(model.conv.parameters())
    with pytest.raises(ValueError, match="float16 parameters"):
        optimizer.add_param_group({"params": [torch.nn.Parameter(torch.zeros(4, dtype=torch.float16))]})
    optimizer.add_param_group({"params": [model.table]})
    conv = MuonAdamW(model.conv.parameters(), **muon_adamw_kwargs(model, None, "conv"))
    with pytest.raises(ValueError, match="give all parameters"):
        conv.add_param_group({"params": [model.table]})
    with pytest.raises(ValueError, match="fixed for the optimizer"):
        conv.add_param_group({"params": [model.table], "muon_scope": "shape"})
    with pytest.raises(TypeError):
        optimizer.add_param_group({"params": [torch.nn.Parameter(torch.zeros(4))], "lr": None})
    assert [len(g["params"]) for g in optimizer.param_groups] == [2, 1]
    assert [len(g["params"]) for g in conv.param_groups] == [2]


@pytest.mark.parametrize(
    ("key", "value"),
    [("betas", (1.0, 0.999)), ("lr", math.nan), ("weight_decay", math.nan), ("momentum", math.nan), ("ns_steps", 5.0)],
)
def test_invalid_settings_raise_before_any_update(key, value):
    """Also when only a later group is invalid: the schedule writes the settings into the groups."""
    model = conv_model()
    with pytest.raises(ValueError, match=key):
        MuonAdamW([{"params": model.parameters(), key: value}])
    optimizer = MuonAdamW([{"params": model[0].parameters()}, {"params": model[2].parameters()}])
    optimizer.param_groups[1][key] = value
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match=key):
        train(model, optimizer, 1)
    torch.testing.assert_close(model.state_dict(), before)
    assert not optimizer.state


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need CUDA")
def test_cuda_graphs_are_bounded_and_the_other_parameter_sets_update_eagerly():
    torch.manual_seed(0)
    matrices = [torch.nn.Parameter(torch.randn(32, 32, device="cuda")) for _ in range(3)]
    reference = [torch.nn.Parameter(p.detach().clone()) for p in matrices]
    graphed, eager = MuonAdamW(matrices, lr=1e-2, cuda_graph=True), MuonAdamW(reference, lr=1e-2)
    for subset in [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)] * 2:
        for i, (p, q) in enumerate(zip(matrices, reference, strict=True)):
            p.grad = torch.randn_like(p) if i in subset else None
            q.grad = None if p.grad is None else p.grad.clone()
        graphed.step()
        eager.step()
    assert len(graphed._graphs) == 4
    torch.testing.assert_close(matrices, reference)


class TableModel(torch.nn.Module):
    """A matrix that is not a conv/linear weight, like the per-rate tables."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3)
        self.table = torch.nn.Parameter(torch.randn(6, 4))

    def forward(self, x):
        return (self.conv(x).mean((0, 2, 3)) * self.table).square().mean()


def test_scope_changes_raise():
    model = TableModel()
    optimizer = MuonAdamW(model.parameters(), **muon_adamw_kwargs(model, None, "conv"))
    model(torch.rand(2, 3, 6, 6)).backward()
    optimizer.step()
    with pytest.raises(ValueError, match="resume it with the same scope"):
        MuonAdamW(model.parameters()).load_state_dict(optimizer.state_dict())
    optimizer.param_groups[0]["muon_scope"] = "shape"
    with pytest.raises(ValueError, match="muon_scope changed"):
        optimizer.step()


def test_muon_after_a_native_adamw_stage_raises():
    """torch AdamW (after a flat MuonAdamW stage, whose masked AdamW keeps moments for every element) keeps the loaded
    group keys and momentum buffers, which are stale for the parameters that it stepped (possibly only some of them)."""
    model = conv_model()
    flat_parameters = FlatParameters(model)

    def muon_adamw():
        return MuonAdamW(flat_parameters.flats.parameters(), lr=1e-2, **muon_adamw_kwargs(model, flat_parameters))

    muon = muon_adamw()
    train(flat_parameters, muon, 2)
    adamw = torch.optim.AdamW(flat_parameters.flats.parameters(), lr=1e-2)
    adamw.load_state_dict(muon.state_dict())
    train(flat_parameters, adamw, 1, start=2)
    with pytest.raises(ValueError, match="unclear which optimizer"):
        muon_adamw().load_state_dict(adamw.state_dict())


def test_states_from_before_the_record_keep_their_momentum():
    """Earlier MuonAdamW checkpoints have no record; their flat AdamW moments must not replace the momentum."""
    model = conv_model()
    flat_parameters = FlatParameters(model)

    def muon_adamw():
        return MuonAdamW(flat_parameters.flats.parameters(), lr=1e-2, **muon_adamw_kwargs(model, flat_parameters))

    muon = muon_adamw()
    train(flat_parameters, muon, 2)
    state = copy.deepcopy(muon.state_dict())
    del state["muon_adamw"]
    resumed = muon_adamw()
    resumed.load_state_dict(state)
    for p in flat_parameters.flats:
        torch.testing.assert_close(resumed.state[p]["momentum_buffer"], muon.state[p]["momentum_buffer"])


def test_conv_scope_needs_routing_information_for_its_layout():
    unflattened = TableModel()
    with pytest.raises(ValueError, match="needs non_layer_params"):
        MuonAdamW(unflattened.parameters(), muon_scope="conv")
    with pytest.raises(ValueError, match="needs flat_views"):
        MuonAdamW(unflattened.parameters(), flat_non_layer=[[True, False, False]])
    model = TableModel()
    flat_parameters = FlatParameters(model)
    flat_views = flat_parameters.flat_views()
    with pytest.raises(ValueError, match="flat_non_layer instead"):
        MuonAdamW(flat_parameters.flats.parameters(), flat_views=flat_views, non_layer_params=[], muon_scope="conv")


@pytest.mark.parametrize("flag", ["maximize", "amsgrad"])
def test_rejects_adamw_states_it_does_not_implement(flag):
    model = conv_model()
    adamw = torch.optim.AdamW(model.parameters(), maximize=flag == "maximize", amsgrad=flag == "amsgrad")
    train(model, adamw, 1)
    with pytest.raises(ValueError, match=flag):
        MuonAdamW(model.parameters()).load_state_dict(adamw.state_dict())


@pytest.mark.parametrize(
    "make", [lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9), lambda p: torch.optim.Adam(p, weight_decay=0.1)]
)
def test_rejects_other_optimizer_states(make):
    """SGD's momentum / nesterov settings or Adam's L2 weight decay would silently replace MuonAdamW's."""
    model = conv_model()
    other = make(model.parameters())
    train(model, other, 1)
    with pytest.raises(ValueError, match="another optimizer's"):
        MuonAdamW(model.parameters()).load_state_dict(other.state_dict())
