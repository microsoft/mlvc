# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import coremltools as ct
import numpy as np
from coremltools.converters.mil.mil import Builder as mb, types as mil_types
from coremltools.converters.mil.mil.passes.graph_pass import AbstractGraphPass
from coremltools.converters.mil.mil.passes.helper import block_context_manager
from coremltools.converters.mil.mil.passes.pass_registry import register_pass
from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource


def _clone_scopes(op) -> list[ScopeInfo]:
    return [ScopeInfo(source=s, data=d) for s, d in op.scopes.items() if s != ScopeSource.COREMLTOOLS_GRAPH_PASS]


def _is_scalar_close(var, target: float, *, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    return (
        var is not None
        and var.val is not None
        and np.size(var.val) == 1
        and bool(np.isclose(var.val, target, rtol=rtol, atol=atol))
    )


def _has_single_consumer(op) -> bool:
    return len(op.outputs) == 1 and len(op.outputs[0].child_ops) == 1


@register_pass(namespace="mlvc", override=True)
class optimize_nv12_io(AbstractGraphPass):
    """Optimize NV12 uint8 ImageType boundaries for CoreML/ANE.

    - Encoder: replace full-res `sub(128) -> mul(1/255) -> split -> pixel_unshuffle /
      UV transpose + pixel_unshuffle` with a single `pixel_unshuffle(blocksize)` on
      packed NV12, low-res UV unpacking + offline conv weight permutation, and low-res
      `sub(128) -> mul(1/256)` with `256/255` folded into `conv.weight` in FP64, then
      fuse `nv12_stem.conv -> concat -> conv` when linear.
    - Decoder: strip trailing integer cast (lowered from PyTorch `.to(uint8)`) and
      redundant `round -> clip(0, 255)` (CoreML `ImageType(GRAYSCALE)` natively rounds
      half-up and clamps to `[0, 255]`). When `H % (2 * blocksize) == 0`, fold
      `mul(255) -> add(128)` into `y_head`/`uv_head`, pack UV via a strided `(2, 1)`
      conv, and run a single `pixel_shuffle(bs)`.
    """

    def apply(self, prog):
        for f in prog.functions.values():
            self._apply_in_block(f)

    @block_context_manager
    def _apply_in_block(self, block):
        self._optimize_decoder_outputs(block)
        self._optimize_encoder_inputs(block)

    @staticmethod
    def _optimize_decoder_outputs(block):
        output_types = getattr(block, "output_types", None) or []
        for out_var, out_type in zip(list(block.outputs), output_types):
            if not isinstance(out_type, ct.ImageType):
                continue

            ops_to_remove = []
            cur = out_var
            if (
                cur.op is not None
                and cur.op.op_type == "cast"
                and mil_types.is_int(cur.dtype)
                and mil_types.is_float(cur.op.x.dtype)
            ):
                ops_to_remove.append(cur.op)
                cur = cur.op.x

            if mil_types.is_int(cur.dtype):
                raise ValueError(f"CoreML ImageType output '{out_type.name}' has unsupported integer dtype {cur.dtype}")

            folded = optimize_nv12_io._try_rewrite_nv12_head(cur)
            if folded is not None:
                nv12_var, extra_ops = folded
                ops_to_remove.extend(extra_ops)
                cur = nv12_var

            if cur is not out_var:
                block.replace_block_output_var(old_var=out_var, new_var=cur)
                for op in ops_to_remove:
                    if all(len(o.child_ops) == 0 for o in op.outputs):
                        block.remove_ops([op])

    @staticmethod
    def _try_rewrite_nv12_head(var):
        clip_op = var.op
        if not (
            clip_op is not None
            and clip_op.op_type == "clip"
            and _is_scalar_close(clip_op.alpha, 0.0)
            and _is_scalar_close(clip_op.beta, 255.0)
        ):
            return None

        round_op = clip_op.x.op
        if round_op is None or round_op.op_type != "round" or not _has_single_consumer(round_op):
            return None

        add_op = round_op.x.op
        if add_op is None or add_op.op_type != "add" or not _has_single_consumer(add_op):
            return None

        if _is_scalar_close(add_op.y, 128.0):
            mul_var = add_op.x
        elif _is_scalar_close(add_op.x, 128.0):
            mul_var = add_op.y
        else:
            return None

        mul_op = mul_var.op
        if mul_op is None or mul_op.op_type != "mul" or not _has_single_consumer(mul_op):
            return None
        if _is_scalar_close(mul_op.y, 255.0):
            nv12_var = mul_op.x
        elif _is_scalar_close(mul_op.x, 255.0):
            nv12_var = mul_op.y
        else:
            return None

        concat_op = nv12_var.op
        if (
            concat_op is None
            or concat_op.op_type != "concat"
            or len(concat_op.values) != 2
            or not _has_single_consumer(concat_op)
        ):
            return None

        ps_y = concat_op.values[0].op
        conv_y = (
            ps_y.x.op if ps_y is not None and ps_y.op_type == "pixel_shuffle" and _has_single_consumer(ps_y) else None
        )

        rs_uv = concat_op.values[1].op
        tr_uv = rs_uv.x.op if rs_uv is not None and rs_uv.op_type == "reshape" and _has_single_consumer(rs_uv) else None
        ps_uv = (
            tr_uv.x.op if tr_uv is not None and tr_uv.op_type == "transpose" and _has_single_consumer(tr_uv) else None
        )
        conv_uv = (
            ps_uv.x.op
            if ps_uv is not None and ps_uv.op_type == "pixel_shuffle" and _has_single_consumer(ps_uv)
            else None
        )

        if not (
            conv_y is not None
            and conv_y.op_type == "conv"
            and _has_single_consumer(conv_y)
            and conv_uv is not None
            and conv_uv.op_type == "conv"
            and _has_single_consumer(conv_uv)
            and conv_uv is not conv_y
        ):
            return None

        assert ps_y is not None and ps_uv is not None
        bs = int(ps_y.upscale_factor.val)
        y_h = int(concat_op.values[0].shape[2])
        y_w = int(concat_op.values[0].shape[3])
        fp16_max = float(np.finfo(np.float16).max)

        # When H % (2 * bs) == 0, fold mul(255)+add(128) into y_head/uv_head, pack UV via
        # a block-diagonal (2, 1) strided conv, and run a single pixel_shuffle(bs).
        if (
            bs % 2 == 0
            and int(ps_uv.upscale_factor.val) == bs // 2
            and y_h % (2 * bs) == 0
            and y_w % bs == 0
            and (conv_y.groups is None or conv_y.groups.val == 1)
            and (conv_uv.groups is None or conv_uv.groups.val == 1)
            and conv_y.weight.val is not None
            and conv_y.bias is not None
            and conv_y.bias.val is not None
            and conv_uv.weight.val is not None
            and conv_uv.weight.val.shape[2:] == (1, 1)
            and conv_uv.bias is not None
            and conv_uv.bias.val is not None
        ):
            uv_bs = bs // 2
            perm = [c * uv_bs * uv_bs + dy * uv_bs + ux for dy in range(uv_bs) for ux in range(uv_bs) for c in range(2)]
            w_y = conv_y.weight.val.astype(np.float64) * 255.0
            b_y = conv_y.bias.val.astype(np.float64) * 255.0 + 128.0
            w_uv = conv_uv.weight.val[perm].astype(np.float64) * 255.0
            b_uv = conv_uv.bias.val[perm].astype(np.float64) * 255.0 + 128.0
            if max(float(np.abs(t).max()) for t in (w_y, b_y, w_uv, b_uv)) < fp16_max:
                c_uv, c_in = w_uv.shape[0], w_uv.shape[1]
                w_uv_2x1 = np.zeros((2 * c_uv, c_in, 2, 1), dtype=conv_uv.weight.val.dtype)
                w_uv_2x1[:c_uv, :, 0, 0] = w_uv[:, :, 0, 0].astype(conv_uv.weight.val.dtype)
                w_uv_2x1[c_uv:, :, 1, 0] = w_uv[:, :, 0, 0].astype(conv_uv.weight.val.dtype)
                b_uv_2x1 = np.concatenate([b_uv, b_uv], axis=0).astype(conv_uv.bias.val.dtype)

                with mb.scope(*_clone_scopes(conv_y)):  # ty: ignore[invalid-argument-type]
                    w_y_c = mb.const(
                        val=w_y.astype(conv_y.weight.val.dtype), before_op=conv_y, name=f"{conv_y.name}_w255"
                    )
                    b_y_c = mb.const(
                        val=b_y.astype(conv_y.bias.val.dtype), before_op=conv_y, name=f"{conv_y.name}_b255"
                    )
                conv_y.set_inputs(weight=w_y_c, bias=b_y_c)

                with mb.scope(*_clone_scopes(conv_uv)):  # ty: ignore[invalid-argument-type]
                    uv_packed = mb.conv(
                        x=conv_uv.x,
                        weight=w_uv_2x1,
                        bias=b_uv_2x1,
                        strides=np.array([2, 1], dtype=np.int32),
                        pad_type="valid",
                        before_op=concat_op,
                        name=f"{conv_uv.name}_nv12_conv2x1",
                    )
                    cat_low = mb.concat(
                        values=(conv_y.outputs[0], uv_packed),
                        axis=2,
                        before_op=concat_op,
                        name=f"{concat_op.name}_lowres",
                    )
                    out_nv12 = mb.pixel_shuffle(
                        x=cat_low,
                        upscale_factor=np.int32(bs),
                        before_op=concat_op,
                        name=f"{concat_op.name}_shuf",
                    )
                return out_nv12, [clip_op, round_op, add_op, mul_op, concat_op, rs_uv, tr_uv, ps_uv, ps_y, conv_uv]

        # Fallback: keep mul(255) -> add(128), only strip round -> clip -> cast.
        return round_op.x, [clip_op, round_op]

    @staticmethod
    def _optimize_encoder_inputs(block):
        input_types = getattr(block, "input_types", None) or []
        image_input_names = {t.name for t in input_types if isinstance(t, ct.ImageType)}
        for name, inp_var in block.inputs.items():
            if name not in image_input_names:
                continue

            cur = inp_var
            while len(cur.child_ops) == 1 and next(iter(cur.child_ops)).op_type == "cast":
                cur = next(iter(cur.child_ops)).outputs[0]
            if len(cur.child_ops) != 1:
                continue

            sub_op = next(iter(cur.child_ops))
            if sub_op.op_type != "sub" or not _has_single_consumer(sub_op) or not _is_scalar_close(sub_op.y, 128.0):
                continue

            mul_op = next(iter(sub_op.outputs[0].child_ops))
            if mul_op.op_type != "mul" or not _has_single_consumer(mul_op):
                continue
            scale_const = mul_op.y if mul_op.y.val is not None else mul_op.x
            if not _is_scalar_close(scale_const, 1.0 / 255.0, rtol=1e-3):
                continue

            split_op = next(iter(mul_op.outputs[0].child_ops))
            if split_op.op_type != "split" or len(split_op.outputs) != 2:
                continue

            y_unshuf = next(iter(split_op.outputs[0].child_ops)) if len(split_op.outputs[0].child_ops) == 1 else None
            rs_uv = next(iter(split_op.outputs[1].child_ops)) if len(split_op.outputs[1].child_ops) == 1 else None
            tr_uv = (
                next(iter(rs_uv.outputs[0].child_ops))
                if rs_uv is not None and rs_uv.op_type == "reshape" and _has_single_consumer(rs_uv)
                else None
            )
            uv_unshuf = (
                next(iter(tr_uv.outputs[0].child_ops))
                if tr_uv is not None and tr_uv.op_type == "transpose" and _has_single_consumer(tr_uv)
                else None
            )
            if not (
                y_unshuf is not None
                and y_unshuf.op_type == "pixel_unshuffle"
                and _has_single_consumer(y_unshuf)
                and uv_unshuf is not None
                and uv_unshuf.op_type == "pixel_unshuffle"
                and _has_single_consumer(uv_unshuf)
            ):
                continue

            cat_op = next(iter(y_unshuf.outputs[0].child_ops))
            if (
                cat_op is not next(iter(uv_unshuf.outputs[0].child_ops))
                or cat_op.op_type != "concat"
                or len(cat_op.values) != 2
                or cat_op.values[0] is not y_unshuf.outputs[0]
                or cat_op.values[1] is not uv_unshuf.outputs[0]
                or not _has_single_consumer(cat_op)
            ):
                continue

            conv_op = next(iter(cat_op.outputs[0].child_ops))
            if conv_op.op_type != "conv":
                continue

            bs = int(y_unshuf.downscale_factor.val)
            y_h = int(split_op.outputs[0].shape[2])
            y_w = int(split_op.outputs[0].shape[3])
            has_const_weight = conv_op.weight.val is not None
            fp16_max = float(np.finfo(np.float16).max)

            if not (
                has_const_weight
                and (conv_op.groups is None or conv_op.groups.val == 1)
                and bs % 2 == 0
                and int(uv_unshuf.downscale_factor.val) == bs // 2
                and y_h % (2 * bs) == 0
                and y_w % bs == 0
            ):
                continue

            uv_bs = bs // 2
            uv_ch = 2 * uv_bs * uv_bs
            y_ch = bs * bs
            w_orig = conv_op.weight.val.astype(np.float64)
            w_uv_new = np.empty_like(w_orig[:, y_ch:])
            for c in range(2):
                for dy in range(uv_bs):
                    for ux in range(uv_bs):
                        old_idx = c * uv_bs * uv_bs + dy * uv_bs + ux
                        new_idx = dy * bs + 2 * ux + c
                        w_uv_new[:, new_idx] = w_orig[:, y_ch + old_idx]
            w_scaled = np.concatenate([w_orig[:, :y_ch], w_uv_new], axis=1) * (256.0 / 255.0)
            if float(np.abs(w_scaled).max()) >= fp16_max:
                continue

            with mb.scope(*_clone_scopes(conv_op)):  # ty: ignore[invalid-argument-type]
                u = mb.pixel_unshuffle(
                    x=cur,
                    downscale_factor=np.uint32(bs),
                    before_op=conv_op,
                    name=f"{conv_op.name}_nv12_unshuf",
                )
                y_new, uv_blk = mb.split(
                    x=u,
                    split_sizes=np.array([y_h // bs, y_h // (2 * bs)], dtype=np.int32),
                    axis=2,
                    before_op=conv_op,
                    name=f"{conv_op.name}_nv12_split",
                )
                uv_r1 = mb.reshape(
                    x=uv_blk,
                    shape=np.array([1, 2, uv_ch, y_h // (2 * bs), y_w // bs], dtype=np.int32),
                    before_op=conv_op,
                    name=f"{conv_op.name}_nv12_uv_r1",
                )
                uv_t = mb.transpose(
                    x=uv_r1,
                    perm=np.array([0, 2, 3, 1, 4], dtype=np.int32),
                    before_op=conv_op,
                    name=f"{conv_op.name}_nv12_uv_t",
                )
                uv_r2 = mb.reshape(
                    x=uv_t,
                    shape=np.array([1, uv_ch, y_h // bs, y_w // bs], dtype=np.int32),
                    before_op=conv_op,
                    name=f"{conv_op.name}_nv12_uv_r2",
                )
                cat_new = mb.concat(
                    values=(y_new, uv_r2),
                    axis=1,
                    before_op=conv_op,
                    name=f"{conv_op.name}_nv12_cat",
                )
                centered = mb.sub(
                    x=cat_new,
                    y=np.float32(128.0),
                    before_op=conv_op,
                    name=f"{conv_op.name}_nv12_sub128",
                )
                scaled = mb.mul(
                    x=centered,
                    y=np.float32(1.0 / 256.0),
                    before_op=conv_op,
                    name=f"{conv_op.name}_nv12_scale",
                )
                w_const = mb.const(
                    val=w_scaled.astype(conv_op.weight.val.dtype),
                    before_op=conv_op,
                    name=f"{conv_op.name}_w_256",
                )
            conv_op.set_inputs(x=scaled, weight=w_const)
            block.remove_ops([cat_op, uv_unshuf, tr_uv, rs_uv, y_unshuf, split_op, mul_op, sub_op])
            optimize_nv12_io._try_fuse_stem_concat_conv(block, conv_op)

    @staticmethod
    def _try_fuse_stem_concat_conv(block, conv1):
        """Fuse `nv12_stem.conv (1x1) -> concat(axis=1) -> conv2 (1x1)` in FP64."""
        if (
            not _has_single_consumer(conv1)
            or conv1.weight.val is None
            or conv1.weight.val.shape[2:] != (1, 1)
            or (conv1.groups is not None and conv1.groups.val != 1)
        ):
            return
        cat_op = next(iter(conv1.outputs[0].child_ops))
        if (
            cat_op.op_type != "concat"
            or cat_op.axis.val != 1
            or len(cat_op.values) != 2
            or not _has_single_consumer(cat_op)
        ):
            return
        if cat_op.values[0] is not conv1.outputs[0]:
            return
        conv2 = next(iter(cat_op.outputs[0].child_ops))
        if (
            conv2.op_type != "conv"
            or conv2.weight.val is None
            or conv2.weight.val.shape[2:] != (1, 1)
            or (conv2.groups is not None and conv2.groups.val != 1)
        ):
            return

        w1 = conv1.weight.val.astype(np.float64)[:, :, 0, 0]
        w2 = conv2.weight.val.astype(np.float64)[:, :, 0, 0]
        c1 = conv1.outputs[0].shape[1]
        w2_a, w2_b = w2[:, :c1], w2[:, c1:]
        w_fused = np.concatenate([(w2_a @ w1)[:, :, None, None], w2_b[:, :, None, None]], axis=1)
        b1 = (
            conv1.bias.val.astype(np.float64)
            if conv1.bias is not None and conv1.bias.val is not None
            else np.zeros(c1, dtype=np.float64)
        )
        b2 = (
            conv2.bias.val.astype(np.float64)
            if conv2.bias is not None and conv2.bias.val is not None
            else np.zeros(w2.shape[0], dtype=np.float64)
        )
        b_fused = b2 + w2_a @ b1
        fp16_max = float(np.finfo(np.float16).max)
        if max(float(np.abs(w_fused).max()), float(np.abs(b_fused).max())) >= fp16_max:
            return

        with mb.scope(*_clone_scopes(conv2)):  # ty: ignore[invalid-argument-type]
            new_cat = mb.concat(
                values=(conv1.x, cat_op.values[1]),
                axis=np.int32(1),
                before_op=conv2,
                name=f"{cat_op.name}_fused",
            )
            new_conv = mb.conv(
                x=new_cat,
                weight=w_fused.astype(conv2.weight.val.dtype),
                bias=b_fused.astype(conv2.weight.val.dtype),
                before_op=conv2,
                name=f"{conv2.name}_fused",
            )
        if block.try_replace_uses_of_var_after_op(anchor_op=conv2, old_var=conv2.outputs[0], new_var=new_conv):
            block.remove_ops([conv2, cat_op, conv1])


@register_pass(namespace="mlvc")
class fast_prediction_workaround(AbstractGraphPass):
    def apply(self, prog):
        for f in prog.functions.values():
            self._apply_workaround_in_block(f)

    def _match_and_replace_pattern(self, block, act_op):
        # Workaround for CoreML fast prediction bug (?)
        # Replace "activation -> split -> add" with "split -> 2 x activation -> add"

        if act_op.op_type not in (
            "silu",
            "relu",
            "gelu",
            "leaky_relu",
        ) or not self._check_next_op_type(act_op, "split"):
            return False
        if act_op.x.shape[1] <= 1024:
            # Workaround is only needed if the number of channels is high
            return False
        split_op = next(iter(act_op.outputs[0].child_ops))
        if not self._check_next_op_type(split_op, "add"):
            return False
        add_op = next(iter(split_op.outputs[0].child_ops))

        # Add "split -> 2 x activation -> add" operations
        new_split_x, new_split_y = mb.split(
            x=act_op.x,
            axis=split_op.axis,
            split_sizes=split_op.split_sizes,
            num_splits=split_op.num_splits,
            name=split_op.name + "_workaround",
            before_op=add_op,
        )

        act_mb = getattr(mb, act_op.op_type)
        act_args = {}
        if act_op.op_type == "leaky_relu":
            act_args["alpha"] = act_op.alpha.val
        new_act_1 = act_mb(x=new_split_x, name=act_op.name + "_workaround_1", before_op=add_op, **act_args)
        new_act_2 = act_mb(x=new_split_y, name=act_op.name + "_workaround_2", before_op=add_op, **act_args)
        new_add_op = mb.add(x=new_act_1, y=new_act_2, name=add_op.name + "_workaround", before_op=add_op)

        # Remove old "activation -> split -> add" operations
        if add_op.enclosing_block.try_replace_uses_of_var_after_op(
            anchor_op=add_op,
            old_var=add_op.outputs[0],
            new_var=new_add_op,
        ):
            block.remove_ops([act_op, split_op, add_op])
            return True

        return False

    @staticmethod
    def _check_next_op_type(op, child_op_type):
        if len(op.outputs) == 0:
            return False
        child_ops = list(op.outputs[0].child_ops)
        return child_ops[0].op_type == child_op_type

    @block_context_manager
    def _apply_workaround_in_block(self, block):
        def help_apply_workaround(block):
            for op in list(block.operations):
                if self._match_and_replace_pattern(block, op):
                    return True
            return False

        block_changed = True
        while block_changed:
            block_changed = help_apply_workaround(block)


@register_pass(namespace="mlvc", override=True)
class pixel_shuffle_workaround(AbstractGraphPass):
    def apply(self, prog):
        for f in prog.functions.values():
            self._apply_workaround_in_block(f)

    def _match_and_replace_pattern(self, block, op):
        if op.op_type != "pixel_shuffle":
            return False
        if op.x.shape[1] < 1024:
            return False
        upscale_factor = op.upscale_factor.val
        num_splits = upscale_factor
        print(f"Found pixel_shuffle op {op.x.shape} (upscale_factor={upscale_factor}, num_splits={num_splits})")

        splits = mb.split(
            x=op.x,
            axis=1,
            num_splits=num_splits,
            name=op.name + "_split",
            before_op=op,
        )
        if not isinstance(splits, (list, tuple)):
            splits = [splits]

        split_shuffles = []
        for i, split in enumerate(splits):
            s = mb.pixel_shuffle(
                x=split,
                upscale_factor=upscale_factor,
                name=op.name + f"_shuffle{i}",
                before_op=op,
            )
            split_shuffles.append(s)

        if len(split_shuffles) == 1:
            concat_op = split_shuffles[0]
        else:
            concat_op = mb.concat(
                values=tuple(split_shuffles),
                axis=1,
                name=op.name + "_concat",
                before_op=op,
            )

        if op.enclosing_block.try_replace_uses_of_var_after_op(
            anchor_op=op,
            old_var=op.outputs[0],
            new_var=concat_op,
        ):
            block.remove_ops([op])
            return True

        return False

    @block_context_manager
    def _apply_workaround_in_block(self, block):
        def help_apply_workaround(block):
            for op in list(block.operations):
                if self._match_and_replace_pattern(block, op):
                    return True
            return False

        block_changed = True
        while block_changed:
            block_changed = help_apply_workaround(block)


def replace_op_var(op, old_var, new_var):
    ops = list(op.enclosing_block.operations)
    op_before = ops[ops.index(op) - 1]
    if not op.enclosing_block.try_replace_uses_of_var_after_op(
        anchor_op=op_before,
        old_var=old_var,
        new_var=new_var,
        end_op=op,
    ):
        raise ValueError(f"Failed to replace {old_var} with {new_var}")


def quantize_op_var(op, input_var, scale=1.0, zero_point=0):
    from coremltools.converters.mil.mil.types import fp16, fp32

    if input_var.dtype not in [fp16, fp32]:
        return False
    if input_var.op.op_type == "dequantize":
        return False
    if input_var.rank == 0:
        return False

    quantize_op = mb.quantize(
        input=input_var,
        zero_point=np.int8(zero_point),
        scale=np.float32(scale),
        output_dtype="int8",
        before_op=op,
        name=f"{input_var.op.name}_quantize",
    )
    dequantize_op = mb.dequantize(
        input=quantize_op,
        zero_point=np.int8(zero_point),
        scale=np.float32(scale),
        before_op=op,
        name=f"{input_var.op.name}_dequantize",
    )

    replace_op_var(op, input_var, dequantize_op)
    return True


@register_pass(namespace="mlvc", override=True)
class dummy_quantize_skip_connections(AbstractGraphPass):
    def apply(self, prog):
        for f in prog.functions.values():
            self._apply_in_block(f)

    def _match_pattern(self, block, op):

        for output in op.outputs:
            child_ops = list(output.child_ops)
            quantize_op = None
            add_ops = []
            multiple_quantize_ops = False
            for child_op in child_ops:
                if child_op.op_type == "quantize":
                    if quantize_op is not None:
                        multiple_quantize_ops = True
                    quantize_op = child_op
                elif child_op.op_type == "add":
                    add_ops.append(child_op)

            if quantize_op is None or len(add_ops) < 1:
                continue

            if multiple_quantize_ops:
                print("Warn: Multiple quantize ops are not supported, skip")
                continue

            for add_op in add_ops:
                scale = 3.0 * 1.0 / 128.0
                zero_point = 0
                dequantize_op = mb.dequantize(
                    input=quantize_op.outputs[0],
                    zero_point=np.int8(zero_point),
                    scale=np.float32(scale),
                    before_op=add_op,
                )
                replace_op_var(add_op, output, dequantize_op)
            return True

        return False

    @block_context_manager
    def _apply_in_block(self, block):
        def help_apply_in_block(block):
            for op in list(block.operations):
                if self._match_pattern(block, op):
                    return True
            return False

        block_changed = True
        while block_changed:
            block_changed = help_apply_in_block(block)


class DummyQuantizeGraphPassBase(AbstractGraphPass):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._match_ops = []
        self._inputs_to_quantize = []

    def apply(self, prog):
        for f in prog.functions.values():
            self._apply_in_block(f)

    def _match_pattern(self, block, op):
        if op.op_type not in self._match_ops:
            return False

        for input_name in self._inputs_to_quantize:
            if input_name not in op.inputs:
                continue
            input_var = op.inputs[input_name]
            if isinstance(input_var, (list, tuple)):
                for var in input_var:
                    if quantize_op_var(op, var, scale=4.0 / 128.0):
                        return True
            else:
                if quantize_op_var(op, input_var, scale=4.0 / 128.0):
                    return True
        return False

    @block_context_manager
    def _apply_in_block(self, block):
        def help_apply_in_block(block):
            for op in list(block.operations):
                if self._match_pattern(block, op):
                    return True
            return False

        block_changed = True
        while block_changed:
            block_changed = help_apply_in_block(block)


@register_pass(namespace="mlvc", override=True)
class dummy_quantize_conv_weight(DummyQuantizeGraphPassBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._match_ops = ["conv"]
        self._inputs_to_quantize = ["weight"]


@register_pass(namespace="mlvc", override=True)
class dummy_quantize_conv_activations(DummyQuantizeGraphPassBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._match_ops = ["conv"]
        self._inputs_to_quantize = ["x"]


@register_pass(namespace="mlvc", override=True)
class dummy_quantize_activation_functions(DummyQuantizeGraphPassBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._match_ops = ["relu", "silu"]
        self._inputs_to_quantize = ["x"]

    def _match_pattern(self, block, op):
        if op.op_type == "relu" and op.x.op.op_type == "conv":
            return False
        return super()._match_pattern(block, op)


@register_pass(namespace="mlvc", override=True)
class dummy_quantize_concat_split(DummyQuantizeGraphPassBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._match_ops = ["split", "concat", "slice_by_index"]
        self._inputs_to_quantize = ["x", "values"]


@register_pass(namespace="mlvc", override=True)
class dummy_quantize_pixel_shuffle(DummyQuantizeGraphPassBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._match_ops = ["pixel_shuffle"]
        self._inputs_to_quantize = ["x"]


@register_pass(namespace="mlvc", override=True)
class dummy_quantize_arithmetics(DummyQuantizeGraphPassBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._match_ops = ["add", "mul", "sub", "round"]
        self._inputs_to_quantize = ["x", "y"]


@register_pass(namespace="mlvc", override=True)
class dummy_quantize_outputs(AbstractGraphPass):
    def apply(self, prog):
        for f in prog.functions.values():
            self._apply_in_block(f)

    def _match_pattern(self, block, op):
        num_child_ops = sum([len(output.child_ops) for output in op.outputs])
        if num_child_ops != 0:
            return False
        if op.op_type == "dequantize":
            return False

        for output in op.outputs:
            # coremltools annotates ScopeInfo.source as str (it requires a ScopeSource) and *scopes as List[ScopeInfo]
            with mb.scope(
                ScopeInfo(source=ScopeSource.TORCHSCRIPT_MODULE_TYPE, data=["dummy_output_quant"]),  # ty: ignore[invalid-argument-type]
                ScopeInfo(source=ScopeSource.TORCHSCRIPT_MODULE_NAME, data=["dummy_output_quant"]),  # ty: ignore[invalid-argument-type]
            ):
                quantize_op = mb.quantize(
                    input=output,
                    zero_point=np.int8(0),
                    scale=np.float32(1.0 / 128),
                    output_dtype="int8",
                    name=f"{output.op.name}_quantize",
                    scopes=op.scopes,
                )
                dequantize_op = mb.dequantize(
                    input=quantize_op,
                    zero_point=np.int8(0),
                    scale=np.float32(1.0 / 128),
                    name=f"{output.op.name}_dequantize",
                )
                op.enclosing_block.replace_block_output_var(
                    old_var=output,
                    new_var=dequantize_op,
                )
                output.name = f"{output.name}_tmp"
                return True
        return False

    @block_context_manager
    def _apply_in_block(self, block):
        def help_apply_in_block(block):
            for op in list(block.operations):
                if self._match_pattern(block, op):
                    return True
            return False

        block_changed = True
        while block_changed:
            block_changed = help_apply_in_block(block)


@register_pass(namespace="mlvc", override=True)
class gather_first(AbstractGraphPass):
    # Moves gather ops (usually requires CPU) to the beginning of the block,
    # so there is higher chance to run model on NPU

    def apply(self, prog):
        for f in prog.functions.values():
            self._apply_in_block(f)

    def _find_parent_ops(self, block, op):
        if op is None:
            return []
        res = [op]
        for name in op.inputs:
            input_var = getattr(op, name)
            input_op = input_var.op
            res.extend(self._find_parent_ops(block, input_op))
        return res

    @block_context_manager
    def _apply_in_block(self, block):
        priority_ops = []
        ops = list(block.operations)
        for op in ops:
            if op.op_type == "gather":
                priority_ops.extend(self._find_parent_ops(block, op))
        priority_ops = set(priority_ops)

        sorted_ids = sorted(range(len(ops)), key=lambda i: (ops[i] not in priority_ops, i))
        if sorted_ids == list(range(len(ops))):
            return

        for op in ops:
            block.operations.remove(op)
        for i in sorted_ids:
            block.operations.insert_op_before(ops[i])


@register_pass(namespace="mlvc", override=True)
class split_gated_conv(AbstractGraphPass):
    """Split conv -> split patterns into N separate convolutions.

    This eliminates the split op and reduces peak tensor size.

    Pattern matched:
        conv(in_ch → N*out_ch, kernel=1x1) → split(axis=1, N outputs)
    Replaced with:
        conv_0 ... conv_N-1 (in_ch → out_ch, kernel=1x1 each)
    """

    max_splits = 2
    min_chunk_size = None

    # Skip splitting these convolutions to keep encoder and decoder consistent.
    # In the encoder the conv output has two consumers so the pattern doesn't match,
    # but in the decoder it does. Skipping avoids a mismatch between the two.
    skip_names = frozenset({"means"})

    def apply(self, prog):
        for f in prog.functions.values():
            self._apply_in_block(f)

    def _match_and_replace_pattern(self, block, conv_op):
        if conv_op.op_type != "conv":
            return False

        # Must be a 1x1 pointwise convolution (no groups)
        weight = conv_op.weight.val
        if weight is None or len(weight.shape) != 4:
            return False
        if weight.shape[2] != 1 or weight.shape[3] != 1:
            return False
        out_channels = weight.shape[0]
        groups_val = conv_op.groups.val if conv_op.groups is not None else 1
        if groups_val != 1:
            return False

        if self.skip_names is not None and any(substr in conv_op.name for substr in self.skip_names):
            return False

        # Must have exactly one consumer: a split along channels
        if len(conv_op.outputs) != 1:
            return False

        child_ops = list(conv_op.outputs[0].child_ops)
        if len(child_ops) != 1 or child_ops[0].op_type != "split":
            return False

        split_op = child_ops[0]
        if split_op.axis is not None and split_op.axis.val != 1:
            return False

        num_splits = len(split_op.outputs)
        if num_splits < 2 or out_channels % num_splits != 0:
            return False

        chunk = out_channels // num_splits
        if self.min_chunk_size is not None and chunk < self.min_chunk_size:
            return False

        if (
            split_op.split_sizes is not None
            and split_op.split_sizes.val is not None
            and any(s != chunk for s in split_op.split_sizes.val)
        ):
            return False

        max_splits = int(self.max_splits) if self.max_splits is not None else None
        if max_splits is not None and num_splits > max_splits:
            return False

        bias = conv_op.bias.val if conv_op.bias is not None and conv_op.bias.val is not None else None

        # Build N new conv ops
        def make_conv(i):
            w = weight[i * chunk : (i + 1) * chunk]
            kwargs = {
                "x": conv_op.x,
                "weight": w,
                "name": f"{conv_op.name}_split_{chr(ord('a') + i)}",
                "before_op": split_op,
            }
            if bias is not None:
                kwargs["bias"] = bias[i * chunk : (i + 1) * chunk]
            return mb.conv(**kwargs)

        new_convs = [make_conv(i) for i in range(num_splits)]

        # Replace uses of split outputs with the new conv outputs
        for old_var, new_var in zip(split_op.outputs, new_convs):
            if not split_op.enclosing_block.try_replace_uses_of_var_after_op(
                anchor_op=split_op,
                old_var=old_var,
                new_var=new_var,
            ):
                return False

        block.remove_ops([conv_op, split_op])
        # print(f"split_gated_conv: split conv '{conv_op.name}' ({out_channels} ch) into {num_splits} ({chunk} ch each)")
        return True

    @block_context_manager
    def _apply_in_block(self, block):
        def help_apply(block):
            for op in list(block.operations):
                if self._match_and_replace_pattern(block, op):
                    return True
            return False

        block_changed = True
        while block_changed:
            block_changed = help_apply(block)


@register_pass(namespace="mlvc", override=True)
class merge_const_gathers(AbstractGraphPass):
    """Merge gathers of constant tables sharing an index into one gather of their concatenation, then split.

    With int8 quantization, Neural Engine compilation fails when more than one gathered tensor (such as per-QP
    quantization steps) feeds the graph, causing int8 ops to fall back to the CPU.
    """

    def apply(self, prog):
        for f in prog.functions.values():
            self._apply_in_block(f)

    @staticmethod
    def _is_const(var, value) -> bool:
        return var is not None and var.val is not None and bool(np.all(var.val == value))

    @staticmethod
    def _cast_preserves_index(src_dtype, dst_dtype) -> bool:
        if not (mil_types.is_int(src_dtype) and mil_types.is_int(dst_dtype)):
            return False
        src_info = np.iinfo(mil_types.nptype_from_builtin(src_dtype))
        dst_info = np.iinfo(mil_types.nptype_from_builtin(dst_dtype))
        return src_info.min >= dst_info.min and src_info.max <= dst_info.max

    @classmethod
    def _index_root(cls, var, num_rows: int):
        while var.op is not None:
            op = var.op
            if op.op_type == "cast" and cls._cast_preserves_index(op.x.dtype, var.dtype):
                var = op.x
                continue
            if op.op_type == "select":
                # negative index wrap-around: select(i >= 0, i, i + num_rows)
                cond, a, b = op.cond.op, op.a, op.b
                if (
                    cond is not None
                    and cond.op_type == "greater_equal"
                    and cond.x is a
                    and cls._is_const(cond.y, 0)
                    and b.op is not None
                    and b.op.op_type == "add"
                    and b.op.x is a
                    and cls._is_const(b.op.y, num_rows)
                ):
                    var = a
                    continue
            break
        return var

    @block_context_manager
    def _apply_in_block(self, block):
        groups: dict[tuple, list] = {}
        for op in block.operations:
            if op.op_type != "gather" or op.x.val is None or not self._is_const(op.axis, 0):
                continue
            if op.batch_dims is not None and not self._is_const(op.batch_dims, 0):
                continue
            table = op.x.val
            if table.ndim < 2:
                continue
            key = (id(self._index_root(op.indices, table.shape[0])), table.shape[0], table.shape[2:], table.dtype)
            groups.setdefault(key, []).append(op)

        for ops in groups.values():
            if len(ops) < 2:
                continue
            first = ops[0]
            sizes = [op.x.val.shape[1] for op in ops]
            kwargs = {}
            if getattr(first, "validate_indices", None) is not None:
                kwargs["validate_indices"] = first.validate_indices.val
            merged = mb.gather(
                x=np.concatenate([op.x.val for op in ops], axis=1),
                indices=first.indices,
                axis=0,
                name=f"{first.name}_merged",
                before_op=first,
                **kwargs,
            )
            parts = mb.split(
                x=merged,
                split_sizes=np.array(sizes, dtype=np.int32),
                axis=first.indices.rank,
                name=f"{first.name}_merged_split",
                before_op=first,
            )
            for op, part in zip(ops, parts):
                if not block.try_replace_uses_of_var_after_op(anchor_op=part.op, old_var=op.outputs[0], new_var=part):
                    raise ValueError(f"merge_const_gathers: failed to replace {op.name}")
            block.remove_ops(ops)
