# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""MuonAdamW, and the optimizer lookup and parameter setup for train.optimizer."""

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence

import torch
from torch import nn

from .flat_parameters import FlatParameters

# Bounds CUDA graph memory (one pool per set of parameters with gradients); sets beyond the first 4 run eagerly.
_MAX_CUDA_GRAPHS = 4
# MuonAdamW marks its state dicts. torch AdamW keeps a loaded state's group keys and momentum buffers but saves only
# "state" and "param_groups", so the mark shows that MuonAdamW saved the state last.
_RECORD = "muon_adamw"
_ADAMW_STATE = {"step", "exp_avg", "exp_avg_sq"}


def _check_settings(group):
    """Rejects settings that would fail or produce non-finite updates after the parameters or state have changed."""
    beta1, beta2 = group["betas"]
    if not (0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError(f"betas must be in [0, 1), got {group['betas']}")
    if not all(math.isfinite(group[key]) and group[key] >= 0 for key in ("lr", "weight_decay")):
        raise ValueError(f"lr and weight_decay must be finite and >= 0, got {group['lr']} and {group['weight_decay']}")
    if not 0 <= group["momentum"] < 1:
        raise ValueError(f"momentum must be in [0, 1), got {group['momentum']}")
    # eps > 0: the masked entries of flat tensors (Muon matrices, padding) may have a zero second moment
    if not group["eps"] > 0:
        raise ValueError(f"eps must be > 0, got {group['eps']}")
    steps = group["ns_steps"]
    if not (isinstance(steps, int) and not isinstance(steps, bool) and steps >= 1):
        raise ValueError(f"ns_steps must be an integer >= 1, got {steps!r}")
    if group["ns_dtype"] not in ("float32", "bfloat16", "float16"):
        raise ValueError(f"ns_dtype must be 'float32', 'bfloat16' or 'float16', got {group['ns_dtype']!r}")


def _gets_muon(scope: str, p: torch.Tensor, non_layer: bool) -> bool:
    """Whether a parameter (a matrix: two dimensions > 1) gets Muon under ``scope``."""
    return p.ndim >= 2 and p.shape[0] > 1 and p[0].numel() > 1 and not (scope == "conv" and non_layer)


def _adamw_terms(params, state, *, lr, betas, eps):
    """Updates the AdamW moments and step of a list of parameters with gradients. Returns the first moments, the
    denominators sqrt(v / (1 - beta2^t)) + eps and the step sizes -lr / (1 - beta1^t) of the update."""
    beta1, beta2 = betas
    for p in params:
        s = state[p]
        if "exp_avg" not in s:
            s["step"] = 0
            s["exp_avg"] = torch.zeros_like(p)
            s["exp_avg_sq"] = torch.zeros_like(p)
        s["step"] += 1
    grads = [p.grad for p in params]
    exp_avgs = [state[p]["exp_avg"] for p in params]
    exp_avg_sqs = [state[p]["exp_avg_sq"] for p in params]
    torch._foreach_lerp_(exp_avgs, grads, 1 - beta1)
    torch._foreach_mul_(exp_avg_sqs, beta2)
    torch._foreach_addcmul_(exp_avg_sqs, grads, grads, 1 - beta2)
    steps = [state[p]["step"] for p in params]
    denoms = torch._foreach_sqrt(exp_avg_sqs)
    torch._foreach_div_(denoms, [math.sqrt(1 - beta2**t) for t in steps])
    torch._foreach_add_(denoms, eps)
    return exp_avgs, denoms, [-lr / (1 - beta1**t) for t in steps]


def _adamw_step(params, state, *, lr, betas, eps, weight_decay):
    """AdamW (as torch.optim.AdamW) for a list of parameters with gradients."""
    if not params:
        return
    torch._foreach_mul_(params, 1 - lr * weight_decay)
    exp_avgs, denoms, step_sizes = _adamw_terms(params, state, lr=lr, betas=betas, eps=eps)
    torch._foreach_addcdiv_(params, exp_avgs, denoms, step_sizes)


def orthogonalize(
    g: torch.Tensor, steps: int = 5, eps: float = 1e-7, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Muon's Newton-Schulz approximation of U V^T for each g = U S V^T in a (n, rows, cols) stack, computed in
    ``dtype`` and returned in float32."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.mT
    # normalized in float32: gradient-sized entries would underflow in float16
    x = (x / (x.norm(dim=(-2, -1), keepdim=True) + eps)).to(dtype)
    for _ in range(steps):
        gram = x @ x.mT
        # a x + (b gram + c gram^2) x
        x = torch.baddbmm(x, torch.baddbmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
    return (x.mT if transposed else x).float()


class MuonAdamW(torch.optim.Optimizer):
    """Muon (orthogonalized Nesterov momentum) for weight matrices, AdamW for the other parameters.

    ============  =======  ======================================================================================
    Parameter     Default  Description
    ============  =======  ======================================================================================
    lr            1e-4     Learning rate; Muon updates are scaled to the RMS of AdamW updates, so AdamW's carries over.
    weight_decay  0.01     Decoupled weight decay.
    momentum      0.95     Muon momentum.
    nesterov      True     Nesterov momentum.
    ns_steps      5        Newton-Schulz iterations.
    betas, eps             AdamW settings of the other parameters (betas in [0, 1), eps > 0).
    cuda_graph    False    Captures the matrix update in a CUDA graph. With train.flat_parameters and a bfloat16
                           (float16 without bfloat16 tensor cores) ns_dtype, the step is about as fast as AdamW's.
                           One graph per set of parameters with gradients, up to 4; other sets update eagerly.
    ns_dtype      float32  Precision of the Newton-Schulz iteration.
    muon_scope    shape    "shape": parameters with two dimensions > 1 get Muon. "conv": only conv/linear weights; the
                           other parameters (non_layer_params) get AdamW. Fixed for a run: a scheduled change or a
                           resume with another scope raises.
    flat_views             For FlatParameters: per flat tensor, a function splitting it into per-parameter views.
    non_layer_params       For "conv": parameters other than conv/linear weights (flat_non_layer: per flat tensor, per
                           view). muon_adamw_kwargs(model, flat_parameters, muon_scope) gives the scope with its
                           routing arguments.
    ============  =======  ======================================================================================

    Parameters must not be float16 (keep them in float32, with autocast for mixed precision). The settings are checked
    for each parameter group (also groups added later) and before each step changes anything, so a schedule cannot set
    invalid values.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        cuda_graph: bool = False,
        ns_dtype: str = "float32",
        muon_scope: str = "shape",
        flat_views: Sequence[Callable[[torch.Tensor], list[torch.Tensor]]] | None = None,
        non_layer_params: Iterable[torch.Tensor] | None = None,
        flat_non_layer: Sequence[Sequence[bool]] | None = None,
    ):
        if muon_scope not in ("shape", "conv"):
            raise ValueError(f"muon_scope must be 'shape' or 'conv', got {muon_scope!r}")
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "betas": betas,
            "eps": eps,
            "cuda_graph": cuda_graph,
            "ns_dtype": ns_dtype,
            "muon_scope": muon_scope,
        }
        super().__init__(params, defaults)
        self._graphs = {}
        if flat_views is None and flat_non_layer is not None:
            raise ValueError("flat_non_layer needs flat_views; give non_layer_params for unflattened parameters")
        if flat_views is not None and non_layer_params is not None:
            raise ValueError("with flat_views, give flat_non_layer instead of non_layer_params")
        self._non_layer = set(non_layer_params or ())
        if muon_scope == "conv" and (flat_non_layer if flat_views is not None else non_layer_params) is None:
            raise ValueError('muon_scope "conv" needs non_layer_params or flat_non_layer (see muon_adamw_kwargs)')
        # flat tensor -> (views, which views get Muon, mask of the other elements)
        self._flat = {}
        if flat_views is not None:
            flats = [p for group in self.param_groups for p in group["params"]]
            if len(flat_views) != len(flats):
                raise ValueError(f"got {len(flat_views)} flat_views for {len(flats)} flat parameters")
            if flat_non_layer is not None and len(flat_non_layer) != len(flats):
                raise ValueError(f"got {len(flat_non_layer)} flat_non_layer entries for {len(flats)} flat parameters")
            for k, (p, views) in enumerate(zip(flats, flat_views, strict=True)):
                shaped = views(p.detach())
                non_layer = flat_non_layer[k] if flat_non_layer is not None else [False] * len(shaped)
                muon = [_gets_muon(muon_scope, v, n) for v, n in zip(shaped, non_layer, strict=True)]
                mask = torch.zeros_like(p, requires_grad=False)
                for v, matrix in zip(views(mask), muon, strict=True):
                    if not matrix:
                        v.fill_(1)
                self._flat[p] = (views, muon, mask)
        self._created = True

    def add_param_group(self, param_group):
        """Also checks each group, including the ones given at construction (torch's constructor adds them with this)."""
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        scope = self.defaults["muon_scope"]
        try:
            if any(p.dtype == torch.float16 for p in group["params"]):
                raise ValueError(
                    "MuonAdamW does not support float16 parameters: AdamW's second moment and eps underflow in"
                    " float16; keep the parameters in float32 (with autocast for mixed precision)"
                )
            if group["muon_scope"] != scope:
                raise ValueError(f"muon_scope is fixed for the optimizer ({scope!r}), got {group['muon_scope']!r}")
            # flat_views and non_layer_params route only the parameters given at construction
            if getattr(self, "_created", False) and (self._flat or scope == "conv"):
                raise ValueError(
                    "with flat parameters or muon_scope 'conv', give all parameters when creating MuonAdamW"
                )
            _check_settings(group)
        except Exception:
            # e.g. a TypeError from a setting of the wrong type: the optimizer keeps its other groups
            self.param_groups.pop()
            raise

    def _is_muon(self, p: torch.Tensor) -> bool:
        return _gets_muon(self.defaults["muon_scope"], p, p in self._non_layer)

    def state_dict(self):
        state_dict = super().state_dict()
        state_dict[_RECORD] = True
        return state_dict

    def _saved_scope(self, state_dict, group) -> str | None:
        """The muon_scope of a saved group, None for an AdamW state."""
        if state_dict.get(_RECORD):
            return group["muon_scope"]
        if "ns_steps" not in group:
            # torch AdamW's settings; torch Adam (L2 weight decay) also has decoupled_weight_decay, set to False
            if not ("betas" in group and "amsgrad" in group and group.get("decoupled_weight_decay", True)):
                raise ValueError("MuonAdamW loads its own or torch AdamW's states; this state is another optimizer's")
            for index in group["params"]:
                keys = set(state_dict["state"].get(index, _ADAMW_STATE))
                if keys != _ADAMW_STATE:
                    raise ValueError(f"an AdamW state has {sorted(keys)} for a parameter, not {sorted(_ADAMW_STATE)}")
            return None
        if "amsgrad" in group:
            # torch AdamW after MuonAdamW, or MuonAdamW before the record after loading an AdamW state
            raise ValueError(
                "the state has MuonAdamW and AdamW settings but no MuonAdamW record, so it is unclear which optimizer"
                " saved it last and whether its momentum buffers are current; resume from a checkpoint saved by this"
                " MuonAdamW or by AdamW alone"
            )
        # saved by MuonAdamW before the record
        return group.get("muon_scope", "shape")

    def load_state_dict(self, state_dict):
        """Also loads torch AdamW states, e.g. from an earlier training stage: Muon's momentum starts from AdamW's first
        moment. MuonAdamW states must have the same muon_scope; other optimizers' states raise. torch AdamW can continue
        from a MuonAdamW state of FlatParameters only: their masked AdamW also keeps moments for the matrices."""
        scope = self.defaults["muon_scope"]
        from_adamw = []
        for group in state_dict["param_groups"]:
            unsupported = [key for key in ("maximize", "amsgrad") if group.get(key)]
            if unsupported:
                raise ValueError(f"MuonAdamW does not implement {' or '.join(unsupported)}, which the state uses")
            saved = self._saved_scope(state_dict, group)
            if saved not in (None, scope):
                raise ValueError(f"the state was saved with muon_scope {saved!r}; resume it with the same scope")
            from_adamw.append(saved is None)
        # the captured graphs use the replaced state tensors
        self._graphs.clear()
        super().load_state_dict(state_dict)
        for group, adamw in zip(self.param_groups, from_adamw, strict=True):
            for key, value in self.defaults.items():
                group.setdefault(key, value)
            for p in group["params"]:
                state = self.state.get(p)
                if not state:
                    continue
                if torch.is_tensor(state.get("step")):
                    state["step"] = int(state["step"].item())
                if p in self._flat:
                    if adamw:
                        state["momentum_buffer"] = state["exp_avg"].clone()
                elif self._is_muon(p):
                    # only the momentum: AdamW moments (of an AdamW or a flat state) would go stale and could be resumed
                    momentum = state["exp_avg"] if adamw else state.get("momentum_buffer")
                    self.state[p] = {} if momentum is None else {"momentum_buffer": momentum}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # all settings are checked before any parameter or state changes (the training schedule can set them)
        for group in self.param_groups:
            if group["muon_scope"] != self.defaults["muon_scope"]:
                raise ValueError(
                    f"muon_scope changed from {self.defaults['muon_scope']!r} to {group['muon_scope']!r} after the"
                    " optimizer was created; it is fixed for a run"
                )
            _check_settings(group)
        for group in self.param_groups:
            flats, muon_params, adamw_params = [], [], []
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p in self._flat:
                    flats.append(p)
                elif self._is_muon(p):
                    muon_params.append(p)
                else:
                    adamw_params.append(p)
            if flats:
                self._flat_step(group, flats)
            _adamw_step(
                adamw_params,
                self.state,
                lr=group["lr"],
                betas=group["betas"],
                eps=group["eps"],
                weight_decay=group["weight_decay"],
            )
            if not muon_params:
                continue
            for p in muon_params:
                if "momentum_buffer" not in self.state[p]:
                    self.state[p]["momentum_buffer"] = torch.zeros_like(p)

            def matrix_lists(grads, matrices=muon_params):
                return matrices, grads, [self.state[p]["momentum_buffer"] for p in matrices]

            self._run_matrix_update(group, muon_params, [p.grad for p in muon_params], matrix_lists)
        return loss

    def _flat_step(self, group, flats):
        lr, weight_decay = group["lr"], group["weight_decay"]
        states = [self.state[p] for p in flats]
        for p, s in zip(flats, states, strict=True):
            if "momentum_buffer" not in s:
                s["momentum_buffer"] = torch.zeros_like(p)
        grads = [p.grad for p in flats]
        masks = [self._flat[p][2] for p in flats]
        # masked AdamW: the masks are 0 on matrices and padding
        torch._foreach_addcmul_(flats, flats, masks, value=-lr * weight_decay)
        exp_avgs, denoms, step_sizes = _adamw_terms(flats, self.state, lr=lr, betas=group["betas"], eps=group["eps"])
        torch._foreach_addcdiv_(flats, torch._foreach_mul(exp_avgs, masks), denoms, step_sizes)

        def matrix_lists(grads):
            matrices, matrix_grads, buffers = [], [], []
            for p, g in zip(flats, grads, strict=True):
                views, muon, _ = self._flat[p]
                for matrix, view, grad, buffer in zip(
                    muon, views(p.detach()), views(g), views(self.state[p]["momentum_buffer"]), strict=True
                ):
                    if matrix:
                        matrices.append(view)
                        matrix_grads.append(grad)
                        buffers.append(buffer)
            return matrices, matrix_grads, buffers

        if any(any(self._flat[p][1]) for p in flats):
            self._run_matrix_update(group, flats, grads, matrix_lists)

    def _run_matrix_update(self, group, params, grads, matrix_lists):
        """Muon update of the (matrices, gradients, momentum buffers) of ``matrix_lists(grads)``."""
        entry = key = None
        if group.get("cuda_graph") and params[0].is_cuda:
            key = (
                id(group),
                group["momentum"],
                group["nesterov"],
                group["ns_steps"],
                group["ns_dtype"],
                tuple(id(p) for p in params),
            )
            entry = self._graphs.get(key)
            # each graph keeps its own memory pool and static gradients
            if entry is None and len(self._graphs) >= _MAX_CUDA_GRAPHS:
                key = None
        if key is None:
            self._matrix_update(group, *matrix_lists(grads), group["lr"], group["weight_decay"])
            return
        if entry is None:
            # warm-up step on a side stream, then capture
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                self._matrix_update(group, *matrix_lists(grads), group["lr"], group["weight_decay"])
            torch.cuda.current_stream().wait_stream(side)
            device = params[0].device
            static_grads = [torch.zeros_like(g) for g in grads]
            lr = torch.zeros((), device=device)
            weight_decay = torch.zeros((), device=device)
            graph = torch.cuda.CUDAGraph()
            # thread_local: other threads (NCCL watchdog, data loader) keep using CUDA
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                self._matrix_update(group, *matrix_lists(static_grads), lr, weight_decay)
            self._graphs[key] = (static_grads, lr, weight_decay, graph)
            return
        static_grads, lr, weight_decay, graph = entry
        torch._foreach_copy_(static_grads, grads)
        lr.fill_(group["lr"])
        weight_decay.fill_(group["weight_decay"])
        graph.replay()

    def _matrix_update(self, group, matrices, grads, buffers, lr, weight_decay):
        """Muon update of `matrices`; `lr` and `weight_decay` are floats, or 0-dim tensors when captured."""
        momentum = group["momentum"]
        by_shape = defaultdict(list)
        for p, g, b in zip(matrices, grads, buffers, strict=True):
            by_shape[tuple(p.shape)].append((p, g, b))
        for triples in by_shape.values():
            same_shape = [p for p, _, _ in triples]
            same_grads = [g for _, g, _ in triples]
            buffers = [b for _, _, b in triples]
            torch._foreach_lerp_(buffers, same_grads, 1 - momentum)
            updates = torch._foreach_lerp(same_grads, buffers, momentum) if group["nesterov"] else buffers
            shape = same_shape[0].shape
            stacked = torch.stack(updates).reshape(len(same_shape), shape[0], -1)
            orthogonal = orthogonalize(stacked, group["ns_steps"], dtype=getattr(torch, group["ns_dtype"]))
            scale = 0.2 * math.sqrt(max(stacked.shape[-2:]))
            torch._foreach_mul_(same_shape, 1 - lr * weight_decay)
            if isinstance(lr, torch.Tensor):
                torch._foreach_add_(same_shape, list((orthogonal * (-scale * lr)).reshape(-1, *shape).unbind(0)))
            else:
                torch._foreach_add_(same_shape, list(orthogonal.reshape(-1, *shape).unbind(0)), alpha=-lr * scale)


OPTIMIZERS: dict[str, type[torch.optim.Optimizer]] = {"MuonAdamW": MuonAdamW}


def get_optimizer_type(name: str) -> type[torch.optim.Optimizer]:
    """A torch.optim optimizer, or MuonAdamW."""
    if name in OPTIMIZERS:
        return OPTIMIZERS[name]
    optimizer_type = getattr(torch.optim, name, None)
    if not (isinstance(optimizer_type, type) and issubclass(optimizer_type, torch.optim.Optimizer)):
        raise ValueError(f"Unknown optimizer {name}")
    return optimizer_type


_LAYERS = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d, nn.Linear)


def muon_adamw_kwargs(model: nn.Module, flat_parameters: FlatParameters | None, muon_scope: str = "shape") -> dict:
    """MuonAdamW's muon_scope and routing arguments for the parameters of ``model`` or the flat tensors of
    ``flat_parameters``: flat_views, and for "conv" the parameters other than conv/linear weights, which it leaves to
    AdamW."""
    kwargs: dict = {"muon_scope": muon_scope}
    if flat_parameters is not None:
        model = flat_parameters.module
        kwargs["flat_views"] = flat_parameters.flat_views()
    if muon_scope != "conv":
        return kwargs
    non_layer = {
        f"{module_name}.{name}" if module_name else name
        for module_name, module in model.named_modules()
        for name, _ in module.named_parameters(recurse=False)
        if not ((isinstance(module, _LAYERS) or getattr(module, "_is_conv_layer", False)) and name == "weight")
    }
    if flat_parameters is None:
        kwargs["non_layer_params"] = [p for n, p in model.named_parameters() if n in non_layer]
    else:
        kwargs["flat_non_layer"] = [[n in non_layer for n in names] for names in flat_parameters.flat_names()]
    return kwargs


__all__ = [
    "OPTIMIZERS",
    "MuonAdamW",
    "get_optimizer_type",
    "muon_adamw_kwargs",
    "orthogonalize",
]
