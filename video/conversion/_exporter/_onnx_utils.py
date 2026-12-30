# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import numpy as np
import onnx
import onnxscript
from onnx import shape_inference
from onnxscript import ir

DEFAULT_ONNX_PASSES = [
    "onnxscript_optimizations",
    "use_space_to_depth",
    "depth_to_space_crd_to_dcr",
    "replace_reciprocal_op",
    "replace_slice_with_split",
    "split_gated_conv",
]


class OnnxOptimizer:
    def __init__(self, model) -> None:
        self._model = model

    def optimize(self, passes=DEFAULT_ONNX_PASSES):
        for pass_name in passes:
            print(f"Running ONNX optimization pass: {pass_name}")
            if pass_name == "fuse_conv_concat_conv":
                self._fuse_conv_concat_conv()
                onnxscript.optimizer.remove_unused_nodes(self._model)
            elif pass_name == "onnxscript_optimizations":
                model_ir = ir.from_proto(self._model)
                onnxscript.optimizer.optimize(model_ir)
                self._model = ir.to_proto(model_ir)
            elif pass_name == "use_space_to_depth":
                self._use_space_to_depth()
                onnxscript.optimizer.remove_unused_nodes(self._model)
            elif pass_name == "depth_to_space_crd_to_dcr":
                self._depth_to_space_crd_to_dcr()
                onnxscript.optimizer.remove_unused_nodes(self._model)
            elif pass_name == "replace_reciprocal_op":
                self._replace_reciprocal_op()
            elif pass_name == "replace_slice_with_split":
                self._replace_slice_with_split()
                onnxscript.optimizer.remove_unused_nodes(self._model)
            elif pass_name == "split_gated_conv" or pass_name.startswith("split_gated_conv:"):
                max_splits = int(pass_name.split(":")[1]) if ":" in pass_name else None
                # Skip splitting these convolutions to keep encoder and decoder consistent.
                # In the encoder the conv output has two consumers so the pattern doesn't match,
                # but in the decoder it does. Skipping avoids a mismatch between the two.
                skip_names = {"y_spatial_prior/conv/conv.2/Conv"}
                self._split_gated_conv(
                    max_splits=max_splits,
                    skip_names=skip_names,
                )
                onnxscript.optimizer.remove_unused_nodes(self._model)
            elif pass_name == "qc_workaround_floor_after_round":
                self._qc_workaround_floor_after_round()
            elif pass_name == "qc_workaround_squeeze_gather_4d":
                self._qc_workaround_squeeze_gather_4d()
            elif pass_name == "qc_workaround_clip_min_only":
                self._qc_workaround_clip_min_only()
            elif pass_name == "qc_workaround_nv12_qdq":
                self._qc_workaround_nv12_qdq()
            elif pass_name == "nv12_output_qdq":
                self._qc_workaround_nv12_qdq(quantize_input=False, quantize_output=True)
            elif pass_name == "qdq_fold_conv_weights":
                self._qdq_fold_conv_weights()
            elif pass_name == "qdq_uint8_activations":
                self._qdq_uint8_activations()
            elif pass_name == "qdq_relu_clip_to_quantize_range":
                self._qdq_relu_clip_to_quantize_range()
            else:
                raise ValueError(f"Unknown pass: {pass_name}")

        # Passes like qc_workaround_squeeze_gather_4d hand-craft new tensors
        # and value_info entries without keeping the rest of the graph's
        # shape info in sync. onnxruntime tolerates the resulting
        # inconsistency, but AI Hub's strict onnx.checker rejects it with
        # e.g. "Inferred shape and existing shape differ in rank: (2) vs
        # (4)". Rebuild value_info from scratch so every saved model is
        # internally consistent, regardless of which passes ran.
        del self._model.graph.value_info[:]
        self._model = shape_inference.infer_shapes(self._model)
        return self._model

    def _replace_reciprocal_op(self):
        # Qualcomm HTP does not support Reciprocal op, replace it with Div(1.0, input)
        graph = self._graph
        if len([node for node in list(graph.node) if node.op_type == "Reciprocal"]) == 0:
            return

        # Create a scalar "1.0" initializer matching the graph's floating-point precision
        is_fp16 = any(
            v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16 for v in (*graph.input, *graph.output)
        ) or any(init.data_type == onnx.TensorProto.FLOAT16 for init in graph.initializer)
        one_init = onnx.helper.make_tensor(
            name="reciprocal_ones_const",
            data_type=onnx.TensorProto.FLOAT16 if is_fp16 else onnx.TensorProto.FLOAT,
            dims=[1],
            vals=[1.0],
        )
        graph.initializer.append(one_init)

        for node in list(graph.node):
            if node.op_type == "Reciprocal":
                new_div = onnx.helper.make_node(
                    "Div",
                    inputs=["reciprocal_ones_const", node.input[0]],
                    outputs=node.output,
                )
                idx = list(graph.node).index(node)
                graph.node.remove(node)
                graph.node.insert(idx, new_div)

    def _qc_workaround_floor_after_round(self):
        # Qualcomm HTP outputs weird non integer values from Round op, add Floor
        # after Round op to fix this
        graph = self._graph
        for node in list(graph.node):
            if node.op_type == "Round":
                rounded_output = node.output[0]
                temp_output = rounded_output + "_temp"
                node.output[0] = temp_output
                floor_node = onnx.helper.make_node(
                    "Floor",
                    inputs=[temp_output],
                    outputs=[rounded_output],
                )
                idx = list(graph.node).index(node)
                graph.node.insert(idx + 1, floor_node)

    def _qc_workaround_squeeze_gather_4d(self):
        # QNN SDK 2.37+ / onnxruntime 1.23.0+ workaround: Gather on 4D initializers
        # with shape [N, C, 1, 1] crashes. Squeeze initializer to [N, C] and insert
        # Reshape after Gather to restore the original [1, C, 1, 1] output shape.
        graph = self._graph
        count = 0
        for node in list(graph.node):
            if node.op_type != "Gather":
                continue

            try:
                axis = self._get_attr(node, "axis").i
            except ValueError:
                axis = 0
            if axis != 0:
                continue

            data_initializer = self._get_initializer(node.input[0])
            if data_initializer is None:
                continue
            dims = list(data_initializer.dims)
            if len(dims) != 4 or dims[2] != 1 or dims[3] != 1:
                continue

            # Squeeze initializer: [N, C, 1, 1] -> [N, C]
            del data_initializer.dims[2:]

            # Insert Reshape after Gather to restore [1, C, 1, 1] shape
            original_output = node.output[0]
            temp_output = original_output + "_squeezed"
            node.output[0] = temp_output

            # Add value_info for the intermediate tensor so Netron displays shape/dtype
            graph.value_info.append(
                onnx.helper.make_tensor_value_info(
                    temp_output,
                    data_initializer.data_type,
                    [1, dims[1]],
                )
            )

            shape_const_name = original_output + "_reshape_shape"
            graph.initializer.append(
                onnx.helper.make_tensor(
                    name=shape_const_name,
                    data_type=onnx.TensorProto.INT64,
                    dims=[4],
                    vals=[1, dims[1], 1, 1],
                )
            )

            reshape_node = onnx.helper.make_node(
                "Reshape",
                inputs=[temp_output, shape_const_name],
                outputs=[original_output],
            )
            idx = list(graph.node).index(node)
            graph.node.insert(idx + 1, reshape_node)

            # print(f"Gather '{node.name}' data squeezed: {dims} -> {list(data_initializer.dims)}")
            count += 1

        if count > 0:
            print(f"qc_workaround_squeeze_gather_4d: transformed {count} Gather node(s)")

    def _qc_workaround_clip_min_only(self):
        # Regression in onnxruntime-qnn==1.23.* (works in 1.22 and 1.24): Clip nodes
        # with only a min bound (optional max left empty) fail QNN EP validation and
        # fall back to CPU, preventing execution on the NPU. This pass replaces such
        # Clip(x, min) nodes with Max(x, min_initializer), which is semantically
        # equivalent and fully supported by QNN HTP.
        graph = self._graph
        count = 0
        for node in list(graph.node):
            if node.op_type != "Clip":
                continue
            has_max = len(node.input) >= 3 and node.input[2] != ""
            if has_max:
                continue
            has_min = len(node.input) >= 2 and node.input[1] != ""
            if not has_min:
                continue

            min_input = node.input[1]

            # Check if the min input comes from a Constant node; if so, convert
            # it to an initializer so Max can consume it directly.
            min_const_node = None
            for n in graph.node:
                if n.op_type == "Constant" and len(n.output) > 0 and n.output[0] == min_input:
                    min_const_node = n
                    break

            if min_const_node is not None:
                # Extract value from the Constant node and create an initializer
                init_name = min_input + "_init"
                value_tensor = self._get_attr(min_const_node, "value").t
                graph.initializer.append(
                    onnx.helper.make_tensor(
                        name=init_name,
                        data_type=value_tensor.data_type,
                        dims=list(value_tensor.dims),
                        vals=value_tensor.raw_data,
                        raw=True,
                    )
                )
                min_input = init_name

            # Replace Clip with Max
            max_node = onnx.helper.make_node(
                "Max",
                inputs=[node.input[0], min_input],
                outputs=list(node.output),
                name=(node.name or "") + "_as_max",
            )
            idx = list(graph.node).index(node)
            graph.node.remove(node)
            graph.node.insert(idx, max_node)
            count += 1

        if count > 0:
            print(f"qc_workaround_clip_min_only: replaced {count} Clip node(s) with Max")
            onnxscript.optimizer.remove_unused_nodes(self._model)

    def _remove_value_info(self, names: set[str]) -> None:
        kept = [vi for vi in self._graph.value_info if vi.name not in names]
        del self._graph.value_info[:]
        self._graph.value_info.extend(kept)

    def _qc_workaround_nv12_qdq(self, *, quantize_input: bool = True, quantize_output: bool = True):
        # Replace NV12 uint8<->float boundary ops with centered QDQ ops (zp=128) for NPU accuracy and speed:
        # - Encoder uint8 input: Cast -> Sub(128) -> Mul(1/255) => DequantizeLinear(fp32 1/255, u8 128) -> Cast, to the
        #   type of the replaced Cast (FP16, or FP32 in a W8A8 model)
        # - Decoder uint8 output: Mul(255) -> Add(128) -> Round -> Clip(0, 255) -> Cast(u8)
        #   => Cast(fp32) -> QuantizeLinear(fp32 1/255, u8 128)
        self._build_lookup_tables()
        graph = self._graph
        graph_outputs = {o.name for o in graph.output}
        producers = {out: node for node in graph.node for out in node.output}
        nv12_scale, nv12_zp = 255.0, 128

        def get_scalar(name: str) -> float | None:
            try:
                arr = self._get_constant(name)
            except ValueError:
                return None
            return float(arr.reshape(-1)[0]) if arr.size == 1 else None

        def single_producer(tensor_name: str, op_type: str, *, internal: bool = True) -> onnx.NodeProto:
            node = producers.get(tensor_name)
            if node is None or node.op_type != op_type:
                raise ValueError(f"Expected {tensor_name!r} to be produced by {op_type}")
            if internal and (tensor_name in graph_outputs or self._get_child_node(node) is None):
                raise ValueError(f"Expected {op_type} {node.name!r} to have a single internal consumer")
            return node

        def single_child(node: onnx.NodeProto, op_type: str) -> onnx.NodeProto:
            child = self._get_child_node(node)
            if node.output[0] in graph_outputs or child is None or child.op_type != op_type:
                raise ValueError(f"Expected {node.op_type} {node.name!r} to feed a single internal {op_type} node")
            return child

        def other_scalar_input(node: onnx.NodeProto, expected: float, *, rtol: float = 1e-5) -> str:
            c0, c1 = get_scalar(node.input[0]), get_scalar(node.input[1])
            if c1 is not None and np.isclose(c1, expected, rtol=rtol):
                return node.input[0]
            if node.op_type != "Sub" and c0 is not None and np.isclose(c0, expected, rtol=rtol):
                return node.input[1]
            raise ValueError(f"Expected {node.op_type}({expected}), got constants ({c0}, {c1})")

        changed = False
        stale_value_info: set[str] = set()

        for value in graph.input if quantize_input else ():
            if value.type.tensor_type.elem_type != onnx.TensorProto.UINT8:
                continue
            cast_nodes = self._input_to_nodes_map.get(value.name, [])
            if len(cast_nodes) != 1 or cast_nodes[0].op_type != "Cast":
                raise ValueError(f"Expected uint8 input {value.name!r} to feed a single Cast node")
            cast_node = cast_nodes[0]
            sub_node = single_child(cast_node, "Sub")
            if other_scalar_input(sub_node, float(nv12_zp)) != cast_node.output[0]:
                raise ValueError(f"Expected Cast {cast_node.name!r} to feed Sub({nv12_zp})")
            mul_node = single_child(sub_node, "Mul")
            if other_scalar_input(mul_node, 1.0 / nv12_scale, rtol=1e-2) != sub_node.output[0]:
                raise ValueError(f"Expected Sub {sub_node.name!r} to feed Mul(1/{int(nv12_scale)})")

            dq_scale, dq_zp = f"{value.name}_nv12_dq_scale", f"{value.name}_nv12_dq_zp"
            f32_out = f"{value.name}_nv12_f32"
            float_type = onnx.helper.get_attribute_value(next(a for a in cast_node.attribute if a.name == "to"))
            graph.initializer.append(
                onnx.numpy_helper.from_array(np.array(1.0 / nv12_scale, dtype=np.float32), dq_scale)
            )
            graph.initializer.append(onnx.numpy_helper.from_array(np.array(nv12_zp, dtype=np.uint8), dq_zp))
            idx = list(graph.node).index(cast_node)
            for n in (cast_node, sub_node, mul_node):
                stale_value_info.update(n.output)
                graph.node.remove(n)
            graph.node.insert(idx, onnx.helper.make_node("DequantizeLinear", [value.name, dq_scale, dq_zp], [f32_out]))
            graph.node.insert(idx + 1, onnx.helper.make_node("Cast", [f32_out], [mul_node.output[0]], to=float_type))
            changed = True

        for value in graph.output if quantize_output else ():
            if value.type.tensor_type.elem_type != onnx.TensorProto.UINT8:
                continue
            cast_node = single_producer(value.name, "Cast", internal=False)
            clip_node = single_producer(cast_node.input[0], "Clip")
            clip_min = get_scalar(clip_node.input[1]) if len(clip_node.input) >= 2 and clip_node.input[1] else None
            clip_max = get_scalar(clip_node.input[2]) if len(clip_node.input) >= 3 and clip_node.input[2] else None
            if (
                clip_min is None
                or clip_max is None
                or not (np.isclose(clip_min, 0.0) and np.isclose(clip_max, nv12_scale))
            ):
                raise ValueError(f"Expected NV12 output Clip(0, {int(nv12_scale)}), got ({clip_min}, {clip_max})")
            round_node = single_producer(clip_node.input[0], "Round")
            add_node = single_producer(round_node.input[0], "Add")
            mul_node = single_producer(other_scalar_input(add_node, float(nv12_zp)), "Mul")
            nv12_in = other_scalar_input(mul_node, nv12_scale)

            q_scale, q_zp = f"{value.name}_nv12_q_scale", f"{value.name}_nv12_q_zp"
            f32_in = f"{value.name}_nv12_f32"
            graph.initializer.append(
                onnx.numpy_helper.from_array(np.array(1.0 / nv12_scale, dtype=np.float32), q_scale)
            )
            graph.initializer.append(onnx.numpy_helper.from_array(np.array(nv12_zp, dtype=np.uint8), q_zp))
            idx = list(graph.node).index(mul_node)
            for n in (mul_node, add_node, round_node, clip_node, cast_node):
                stale_value_info.update(n.output)
                graph.node.remove(n)
            graph.node.insert(idx, onnx.helper.make_node("Cast", [nv12_in], [f32_in], to=onnx.TensorProto.FLOAT))
            graph.node.insert(idx + 1, onnx.helper.make_node("QuantizeLinear", [f32_in, q_scale, q_zp], [value.name]))
            changed = True

        if not changed:
            return
        onnxscript.optimizer.remove_unused_nodes(self._model)
        self._remove_value_info(stale_value_info)

    def _fuse_conv_concat_conv(self):
        # Fuse linear 1x1 Conv -> Concat(axis=1) -> 1x1 Conv (e.g., encoder conv1 into conv2.0.adaptor)
        # by folding W1/b1 into the matching channel slice of W2 and b2.
        def is_plain_1x1_conv(node: onnx.NodeProto) -> bool:
            if node.op_type != "Conv" or len(node.input) < 2:
                return False
            w_init = self._get_initializer(node.input[1])
            if w_init is None or len(w_init.dims) != 4 or list(w_init.dims[2:]) != [1, 1]:
                return False
            for attr in node.attribute:
                if attr.name == "group" and attr.i != 1:
                    return False
                if attr.name in ("strides", "dilations") and any(v != 1 for v in attr.ints):
                    return False
                if attr.name == "pads" and any(v != 0 for v in attr.ints):
                    return False
                if attr.name == "kernel_shape" and list(attr.ints) != [1, 1]:
                    return False
            return True

        while True:
            self._build_lookup_tables()
            graph = self._graph
            graph_outputs = {o.name for o in graph.output}
            model_changed = False
            for conv1 in list(graph.node):
                if not is_plain_1x1_conv(conv1) or conv1.output[0] in graph_outputs:
                    continue
                concat = self._get_child_node(conv1)
                if concat is None or concat.op_type != "Concat" or concat.output[0] in graph_outputs:
                    continue
                try:
                    if self._get_attr(concat, "axis").i != 1:
                        continue
                except ValueError:
                    continue
                if list(concat.input).count(conv1.output[0]) != 1:
                    continue
                conv2 = self._get_child_node(concat)
                if conv2 is None or not is_plain_1x1_conv(conv2):
                    continue
                if len(self._input_to_nodes_map.get(conv2.input[1], [])) != 1:
                    continue
                if (
                    len(conv2.input) >= 3
                    and conv2.input[2]
                    and len(self._input_to_nodes_map.get(conv2.input[2], [])) != 1
                ):
                    continue

                slot = list(concat.input).index(conv1.output[0])
                try:
                    ch_start = sum(self._get_tensor_shape(inp)[1] for inp in concat.input[:slot])
                except ValueError:
                    continue

                w1_init = self._get_initializer(conv1.input[1])
                w2_init = self._get_initializer(conv2.input[1])
                assert w1_init is not None and w2_init is not None
                c1_out = w1_init.dims[0]
                if ch_start + c1_out > w2_init.dims[1]:
                    continue

                has_b1 = len(conv1.input) >= 3 and bool(conv1.input[2])
                has_b2 = len(conv2.input) >= 3 and bool(conv2.input[2])
                b1_init = self._get_initializer(conv1.input[2]) if has_b1 else None
                b2_init = self._get_initializer(conv2.input[2]) if has_b2 else None
                if (has_b1 and b1_init is None) or (has_b2 and b2_init is None):
                    continue

                w1 = onnx.numpy_helper.to_array(w1_init).astype(np.float64).squeeze(-1).squeeze(-1)
                b1 = (
                    onnx.numpy_helper.to_array(b1_init).astype(np.float64)
                    if b1_init is not None
                    else np.zeros(c1_out, dtype=np.float64)
                )
                w2_arr = onnx.numpy_helper.to_array(w2_init)
                w2 = w2_arr.astype(np.float64).squeeze(-1).squeeze(-1)
                b2 = (
                    onnx.numpy_helper.to_array(b2_init).astype(np.float64)
                    if b2_init is not None
                    else np.zeros(w2.shape[0], dtype=np.float64)
                )

                w2_slice = w2[:, ch_start : ch_start + c1_out]
                w_new = np.concatenate([w2[:, :ch_start], w2_slice @ w1, w2[:, ch_start + c1_out :]], axis=1)
                b_new = w2_slice @ b1 + b2
                if float(np.abs(w_new).max()) >= 10000.0 or float(np.abs(b_new).max()) >= 10000.0:
                    continue

                w2_init.CopyFrom(
                    onnx.numpy_helper.from_array(w_new[:, :, None, None].astype(w2_arr.dtype), w2_init.name)
                )
                if b2_init is not None:
                    b2_init.CopyFrom(onnx.numpy_helper.from_array(b_new.astype(w2_arr.dtype), b2_init.name))
                elif b1_init is not None:
                    b_name = f"{conv2.name or conv2.output[0]}_fused_bias"
                    graph.initializer.append(onnx.numpy_helper.from_array(b_new.astype(w2_arr.dtype), b_name))
                    if len(conv2.input) < 3:
                        conv2.input.append(b_name)
                    else:
                        conv2.input[2] = b_name

                producers = {out: n for n in graph.node for out in n.output}
                inner_concat = producers.get(conv1.input[0])
                stale = {conv1.output[0], concat.output[0]}
                if (
                    inner_concat is not None
                    and inner_concat.op_type == "Concat"
                    and conv1.input[0] not in graph_outputs
                    and self._get_child_node(inner_concat) is conv1
                    and any(a.name == "axis" and a.i == 1 for a in inner_concat.attribute)
                ):
                    new_inputs = list(concat.input)
                    new_inputs[slot : slot + 1] = list(inner_concat.input)
                    concat.input[:] = new_inputs
                    graph.node.remove(inner_concat)
                    stale.add(inner_concat.output[0])
                else:
                    concat.input[slot] = conv1.input[0]
                graph.node.remove(conv1)
                self._remove_value_info(stale)
                print(f"fuse_conv_concat_conv: fused {conv1.name} into {conv2.name}")
                model_changed = True
                break
            if not model_changed:
                break

    def _qdq_fold_conv_weights(self):
        # Fold QDQ conv weights to int8 and biases to int32 (scale = input_scale * weight_scale) so ORT/QNN form
        # quantized Conv node units without needing runtime constant folding.
        graph = self._graph
        producers = {output: node for node in graph.node for output in node.output}
        constant = self._try_get_constant

        def axis_of(node):
            try:
                return self._get_attr(node, "axis").i
            except ValueError:
                return 1

        def add_initializer(name, array):
            graph.initializer.append(onnx.numpy_helper.from_array(array, name))
            return name

        count = 0
        for conv in [node for node in graph.node if node.op_type == "Conv"]:
            input_dq = producers.get(conv.input[0])
            weight_dq = producers.get(conv.input[1])
            if input_dq is None or input_dq.op_type != "DequantizeLinear":
                continue
            if weight_dq is None or weight_dq.op_type != "DequantizeLinear":
                continue
            weight_scale = constant(weight_dq.input[1])
            input_scale = constant(input_dq.input[1])
            if weight_scale is None or input_scale is None or input_scale.size != 1:
                continue

            weight_q = producers.get(weight_dq.input[0])
            if weight_q is not None and weight_q.op_type == "QuantizeLinear":
                weight = constant(weight_q.input[0])
                q_scale, q_zero_point = constant(weight_q.input[1]), constant(weight_q.input[2])
                dq_zero_point = constant(weight_dq.input[2]) if len(weight_dq.input) > 2 else None
                if weight is None or q_scale is None or q_zero_point is None or dq_zero_point is None:
                    continue
                if not (np.array_equal(q_scale, weight_scale) and np.array_equal(q_zero_point, dq_zero_point)):
                    continue
                if axis_of(weight_q) != axis_of(weight_dq):
                    continue
                shape = [1] * weight.ndim
                if weight_scale.ndim == 1:
                    shape[axis_of(weight_q)] = -1
                info = np.iinfo(q_zero_point.dtype)
                quantized = np.rint(weight / weight_scale.reshape(shape)) + q_zero_point.reshape(shape).astype(np.int64)
                quantized = np.clip(quantized, info.min, info.max).astype(q_zero_point.dtype)
                weight_dq.input[0] = add_initializer(f"{weight_dq.input[0]}_folded", quantized)

            if len(conv.input) > 2 and conv.input[2]:
                bias = constant(conv.input[2])
                if bias is None or not np.issubdtype(bias.dtype, np.floating):
                    continue
                bias_scale = (input_scale.reshape(()) * weight_scale).astype(np.float32)
                # FP64: in FP32 the clip bound INT32_MAX rounds to 2**31, which the int32 cast wraps around
                codes = np.rint(bias.astype(np.float64) / bias_scale.astype(np.float64))
                int32 = np.iinfo(np.int32)
                if np.abs(codes).max() > int32.max:
                    raise ValueError(
                        f"qdq_fold_conv_weights: the bias of {conv.name!r} does not fit int32 codes at scale "
                        f"input_scale * weight_scale (largest code {np.abs(codes).max():.3g})"
                    )
                quantized_bias = codes.astype(np.int32)
                prefix = f"{conv.input[2]}_{count}_int32"
                bias_dq = onnx.helper.make_node(
                    "DequantizeLinear",
                    inputs=[
                        add_initializer(prefix, quantized_bias),
                        add_initializer(f"{prefix}_scale", bias_scale),
                        add_initializer(f"{prefix}_zero_point", np.zeros_like(bias_scale, dtype=np.int32)),
                    ],
                    outputs=[f"{prefix}_dequantized"],
                    name=f"{conv.name}_bias_DequantizeLinear",
                )
                if bias_scale.ndim == 1:
                    bias_dq.attribute.append(onnx.helper.make_attribute("axis", 0))
                graph.node.insert(list(graph.node).index(conv), bias_dq)
                conv.input[2] = bias_dq.output[0]
            count += 1

        if count > 0:
            print(f"qdq_fold_conv_weights: folded the weights and quantized the bias of {count} QDQ Conv node(s)")
            self._remove_unused_nodes_and_initializers()

    def _qdq_uint8_activations(self):
        # Re-encode int8 activation QDQ pairs as uint8 (zp + 128); Qualcomm HTP rejects some int8-activation ops.
        graph = self._graph
        initializers = {initializer.name: initializer for initializer in graph.initializer}
        retyped = set()
        count = 0
        for node in graph.node:
            if node.op_type not in ("QuantizeLinear", "DequantizeLinear") or len(node.input) < 3:
                continue
            if node.input[0] in initializers:
                continue  # weights stay int8 (symmetric per-channel)
            zero_point = initializers.get(node.input[2])
            if zero_point is None or zero_point.data_type != onnx.TensorProto.INT8:
                continue
            name = f"{node.input[2]}_uint8"
            if name not in initializers:
                value = onnx.numpy_helper.to_array(zero_point).astype(np.int16) + 128
                initializers[name] = onnx.numpy_helper.from_array(value.astype(np.uint8), name)
                graph.initializer.append(initializers[name])
            node.input[2] = name
            if node.op_type == "QuantizeLinear":
                retyped.add(node.output[0])
            count += 1

        if count > 0:
            value_info = [value for value in graph.value_info if value.name not in retyped]
            del graph.value_info[:]
            graph.value_info.extend(value_info)
            print(f"qdq_uint8_activations: re-encoded {count} int8 activation QuantizeLinear/DequantizeLinear node(s)")
            self._remove_unused_nodes_and_initializers()

    def _qdq_relu_clip_to_quantize_range(self):
        # On Qualcomm HTP, Clip on a dequantized tensor either falls back to float or miscomputes when followed by
        # QuantizeLinear. Replace Clip(0, high) with Relu + QDQ on the input grid (top code aligned to `high`), which
        # stays in int8 and prevents DoubleQDQPairsRemover from merging the pair.
        graph = self._graph
        producers = {output: node for node in graph.node for output in node.output}
        consumers: dict[str, list] = {}
        for node in graph.node:
            for name in node.input:
                consumers.setdefault(name, []).append(node)
        graph_outputs = {output.name for output in graph.output}
        constant = self._try_get_constant

        count = upper = 0
        for clip in [node for node in graph.node if node.op_type == "Clip"]:
            dq = producers.get(clip.input[0])
            users = consumers.get(clip.output[0], [])
            if dq is None or dq.op_type != "DequantizeLinear" or len(dq.input) < 3 or clip.output[0] in graph_outputs:
                continue
            if not users or all(user.op_type == "QuantizeLinear" for user in users):
                continue
            scale, zero_point = constant(dq.input[1]), constant(dq.input[2])
            if scale is None or zero_point is None or scale.size != 1 or zero_point.size != 1:
                continue
            low = constant(clip.input[1]) if len(clip.input) > 1 and clip.input[1] else None
            high = constant(clip.input[2]) if len(clip.input) > 2 and clip.input[2] else None
            if low is None or float(low.reshape(())) != 0.0 or (len(clip.input) > 2 and clip.input[2] and high is None):
                continue
            info = np.iinfo(zero_point.dtype)
            scale_value, zero_point_value = float(scale.reshape(())), int(zero_point.reshape(()))
            output_zero_point = dq.input[2]
            if high is not None and (info.max - zero_point_value) * scale_value > float(high.reshape(())):
                top_code = round(float(high.reshape(())) / scale_value)
                if not 0 <= top_code <= info.max - info.min:
                    continue
                output_zero_point = f"{clip.name}_zero_point"
                graph.initializer.append(
                    onnx.numpy_helper.from_array(np.array(info.max - top_code, zero_point.dtype), output_zero_point)
                )
                upper += 1

            index = list(graph.node).index(clip)
            graph.node.remove(clip)
            relu, quantized = f"{clip.output[0]}_relu", f"{clip.output[0]}_quantized"
            for node in (
                onnx.helper.make_node("Relu", [clip.input[0]], [relu], name=f"{clip.name}_relu"),
                onnx.helper.make_node(
                    "QuantizeLinear", [relu, dq.input[1], output_zero_point], [quantized], name=f"{clip.name}_q"
                ),
                onnx.helper.make_node(
                    "DequantizeLinear",
                    [quantized, dq.input[1], output_zero_point],
                    [clip.output[0]],
                    name=f"{clip.name}_dq",
                ),
            ):
                graph.node.insert(index, node)
                index += 1
            count += 1

        if count > 0:
            print(
                f"qdq_relu_clip_to_quantize_range: replaced {count} Clip(0, high) node(s) of dequantized tensors by Relu and "
                f"requantization ({upper} with an upper bound inside the input range)"
            )

    def _use_space_to_depth(self):
        # Qualcomm HTP does not support PixelUnshuffle, replace it with SpaceToDepth
        while True:
            self._build_lookup_tables()
            model_changed = False
            for node in self._graph.node:
                if self._try_replace_pixel_unshuffle(node):
                    print("PixelUnshuffle node replaced")
                    model_changed = True
                    break
            if not model_changed:
                break

    def _depth_to_space_crd_to_dcr(self):
        while True:
            self._build_lookup_tables()
            model_changed = False
            for node in self._graph.node:
                if self._try_replace_pixel_shuffle(node):
                    print("PixelShuffle node replaced")
                    model_changed = True
                    break
            if not model_changed:
                break

    def _replace_slice_with_split(self):
        while True:
            self._build_lookup_tables()
            model_changed = False
            for node in self._graph.node:
                if self._try_replace_slice_chunking(node):
                    model_changed = True
                    break
            if not model_changed:
                break

    @property
    def _graph(self):
        return self._model.graph

    def _build_lookup_tables(self):
        self._input_to_nodes_map = {}
        for node in self._graph.node:
            for input_name in node.input:
                if input_name not in self._input_to_nodes_map:
                    self._input_to_nodes_map[input_name] = []
                self._input_to_nodes_map[input_name].append(node)

    @staticmethod
    def _get_attr(node, name):
        for attr in node.attribute:
            if attr.name == name:
                return attr
        raise ValueError(f"Attribute {name} not found")

    def _get_initializer(self, name):
        for initializer in self._graph.initializer:
            if initializer.name == name:
                return initializer
        return None

    def _get_constant(self, name):
        for node in self._graph.node:
            if node.op_type == "Constant" and node.output[0] == name:
                return onnx.numpy_helper.to_array(node.attribute[0].t)
        initializer = self._get_initializer(name)
        if initializer is not None:
            return onnx.numpy_helper.to_array(initializer)
        raise ValueError(f"Constant {name} not found")

    def _try_get_constant(self, name):
        try:
            return self._get_constant(name)
        except ValueError:
            return None

    def _remove_unused_nodes_and_initializers(self):
        onnxscript.optimizer.remove_unused_nodes(self._model)

        def collect_used(graph) -> set[str]:
            names = {output.name for output in graph.output}
            for node in graph.node:
                names.update(node.input)
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH:
                        names.update(collect_used(attr.g))
                    elif attr.type == onnx.AttributeProto.GRAPHS:
                        for sub in attr.graphs:
                            names.update(collect_used(sub))
            return names

        graph = self._graph
        used = collect_used(graph)
        for initializer in [initializer for initializer in graph.initializer if initializer.name not in used]:
            graph.initializer.remove(initializer)

    def _get_tensor_shape(self, name):
        for value_info in self._graph.value_info:
            if value_info.name == name:
                shape = [dim.dim_value for dim in value_info.type.tensor_type.shape.dim]
                return shape
        raise ValueError(f"Tensor {name} not found in value_info")

    def _get_child_node(self, node):
        if len(node.output) != 1:
            return None
        output_name = node.output[0]
        if output_name not in self._input_to_nodes_map:
            return None
        child_nodes = self._input_to_nodes_map[output_name]
        if len(child_nodes) != 1:
            return None
        return child_nodes[0]

    # PixelUnshuffle -> SpaceToDepth

    def _match_unshuffle_pattern(self, node):
        # TODO: Add more checks to be sure that the pattern corresponds to PixelUnshuffle
        reshape_node1 = node
        if reshape_node1.op_type != "Reshape":
            return None

        transpose_node = self._get_child_node(reshape_node1)
        if transpose_node is None or transpose_node.op_type != "Transpose":
            return None

        reshape_node2 = self._get_child_node(transpose_node)
        if reshape_node2 is None or reshape_node2.op_type != "Reshape":
            return None

        conv_node = self._get_child_node(reshape_node2)
        if conv_node is None:
            return None

        concat_node = None
        if conv_node.op_type == "Concat":
            try:
                if self._get_attr(conv_node, "axis").i != 1:
                    return None
            except ValueError:
                return None
            concat_node = conv_node
            conv_node = self._get_child_node(conv_node)
            if conv_node is None or conv_node.op_type != "Conv":
                return None
        elif conv_node.op_type != "Conv":
            return None

        return (reshape_node1, transpose_node, reshape_node2, conv_node, concat_node)

    def _try_replace_pixel_unshuffle(self, node):
        # torch exports PixelUnshuffle as Reshape -> Transpose -> Reshape
        # we assume Reshape -> Transpose -> Reshape -> Conv pattern
        # or Reshape -> Transpose -> Reshape -> Concat -> Conv pattern (used in DMC-6.5 encoder)
        matched_nodes = self._match_unshuffle_pattern(node)
        if matched_nodes is None:
            return False

        reshape_node1, transpose_node, reshape_node2, conv_node, concat_node = matched_nodes

        # Create a new SpaceToDepth node
        blocksize = self._get_constant(reshape_node1.input[1])[-1]
        depth_to_space_node = onnx.helper.make_node(
            "SpaceToDepth",
            inputs=[reshape_node1.input[0]],
            outputs=[reshape_node2.output[0]],
            blocksize=blocksize,
        )

        # Permute the weights
        weights_initializer = self._get_initializer(conv_node.input[1])
        if weights_initializer is None:
            raise ValueError("Conv weights not found")
        weights = onnx.numpy_helper.to_array(weights_initializer)

        if concat_node is not None:
            concat_idx = list(concat_node.input).index(reshape_node2.output[0])
            ch_start = sum(self._get_tensor_shape(inp)[1] for inp in concat_node.input[:concat_idx])
            ch_end = ch_start + self._get_tensor_shape(reshape_node2.output[0])[1]
            w_slice = weights[:, ch_start:ch_end]
        else:
            ch_start, ch_end = 0, weights.shape[1]
            w_slice = weights

        original_shape = w_slice.shape
        new_shape = (
            w_slice.shape[0],
            w_slice.shape[1] // (blocksize**2),
            blocksize,
            blocksize,
            w_slice.shape[2],
            w_slice.shape[3],
        )
        w_slice = w_slice.reshape(new_shape).transpose(0, 2, 3, 1, 4, 5).reshape(original_shape)

        if concat_node is not None:
            weights = np.concatenate([weights[:, :ch_start], w_slice, weights[:, ch_end:]], axis=1)
        else:
            weights = w_slice

        weights_initializer.CopyFrom(onnx.numpy_helper.from_array(weights, weights_initializer.name))

        # Modify graph
        graph = self._graph
        graph.node.insert(list(graph.node).index(reshape_node2) + 1, depth_to_space_node)
        graph.node.remove(reshape_node1)
        graph.node.remove(transpose_node)
        graph.node.remove(reshape_node2)

        return True

    # DepthToSpace CRD -> DCR

    def _match_pixel_shuffle_pattern(self, node):
        conv_node = node
        if conv_node.op_type != "Conv":
            return None
        depth_to_space = self._get_child_node(conv_node)
        if depth_to_space is None or depth_to_space.op_type != "DepthToSpace":
            return None
        mode = self._get_attr(depth_to_space, "mode").s.decode("utf-8")
        if mode != "CRD":
            return None
        return (conv_node, depth_to_space)

    def _try_replace_pixel_shuffle(self, node):
        matched_nodes = self._match_pixel_shuffle_pattern(node)
        if matched_nodes is None:
            return False
        conv_node, depth_to_space = matched_nodes
        blocksize = self._get_attr(depth_to_space, "blocksize").i

        weights_initializer = self._get_initializer(conv_node.input[1])
        if weights_initializer is None:
            raise ValueError("Conv weights not found")
        weights = onnx.numpy_helper.to_array(weights_initializer)

        bias_initializer = self._get_initializer(conv_node.input[2])
        if bias_initializer is None:
            raise ValueError("Conv bias not found")
        bias = onnx.numpy_helper.to_array(bias_initializer)

        # Permute the weights
        original_weights_shape = weights.shape
        weights = (
            weights.reshape(
                (
                    weights.shape[0] // (blocksize**2),
                    blocksize,
                    blocksize,
                    weights.shape[1],
                    weights.shape[2],
                    weights.shape[3],
                )
            )
            .transpose(1, 2, 0, 3, 4, 5)
            .reshape(original_weights_shape)
        )
        weights_initializer.CopyFrom(onnx.numpy_helper.from_array(weights, weights_initializer.name))

        # Permute the bias
        original_bias_shape = bias.shape
        bias = (
            bias.reshape((bias.shape[0] // (blocksize**2), blocksize, blocksize))
            .transpose(1, 2, 0)
            .reshape(original_bias_shape)
        )
        bias_initializer.CopyFrom(onnx.numpy_helper.from_array(bias, bias_initializer.name))

        # Modify the existing DepthToSpace node's mode attribute
        self._get_attr(depth_to_space, "mode").s = b"DCR"

        return True

    # Replace 2 x Slice with Split

    def _match_chunk_pattern(self, node):
        if node.op_type == "Constant":
            return None

        for output in node.output:
            slice_nodes = [n for n in self._input_to_nodes_map.get(output, []) if n.op_type == "Slice"]
            if len(slice_nodes) < 2:
                continue

            chunk_axes = []
            chunk_sizes = []
            for slice_node in slice_nodes:
                starts = self._get_constant(slice_node.input[1])[0]
                ends = self._get_constant(slice_node.input[2])[0]
                axis = self._get_constant(slice_node.input[3])[0]
                chunk_axes.append(axis)
                chunk_sizes.append(ends - starts)

            if len(set(chunk_axes)) != 1 or len(set(chunk_sizes)) != 1 or chunk_axes[0] != 1:
                print(f"Invalid chunk pattern for {output}: axes={chunk_axes}, sizes={chunk_sizes}")
                continue

            axis = chunk_axes[0]
            return (node, slice_nodes, axis)

        return None

    def _try_replace_slice_chunking(self, node):
        matched_nodes = self._match_chunk_pattern(node)
        if matched_nodes is None:
            return False
        source_node, slice_nodes, axis = matched_nodes

        split_node = onnx.helper.make_node(
            "Split",
            inputs=[slice_nodes[0].input[0]],
            outputs=[n.output[0] for n in slice_nodes],
            axis=axis,
            num_outputs=len(slice_nodes),
        )

        graph = self._graph
        graph.node.insert(list(graph.node).index(source_node) + 1, split_node)
        for slice_node in slice_nodes:
            graph.node.remove(slice_node)

        return True

    def _split_gated_conv(self, max_splits=None, min_chunk_size=None, skip_names=None):
        """Split conv -> split into N separate convolutions.

        Pattern: conv(in_ch → N*out_ch, kernel=1x1, groups=1) → split(axis=1, num_splits=N)
        Replaced: conv_0(in_ch → out_ch) + ... + conv_N-1(in_ch → out_ch)

        Args:
            max_splits: Maximum number of splits to allow. None means no limit.
            min_chunk_size: Minimum output channels per split. None means no limit.
            skip_names: Set of substrings; skip convolutions whose name contains any of them.
        """
        while True:
            self._build_lookup_tables()
            model_changed = False
            for node in self._graph.node:
                if self._try_split_gated_conv(node, max_splits, min_chunk_size, skip_names):
                    model_changed = True
                    break
            if not model_changed:
                break

    def _try_split_gated_conv(self, conv_node, max_splits=None, min_chunk_size=None, skip_names=None):

        if conv_node.op_type != "Conv":
            return False

        weights_init = self._get_initializer(conv_node.input[1])
        if weights_init is None:
            return False
        weights = onnx.numpy_helper.to_array(weights_init)
        out_ch = weights.shape[0]
        if len(weights.shape) != 4 or weights.shape[2] != 1 or weights.shape[3] != 1:
            return False
        try:
            if self._get_attr(conv_node, "group").i != 1:
                return False
        except ValueError:
            pass  # no group attr means groups=1

        if skip_names and any(s in conv_node.name for s in skip_names):
            return False

        # Match either Conv → Split  OR  Conv → Slice, Slice, ...
        conv_output = conv_node.output[0]
        consumers = self._input_to_nodes_map.get(conv_output, [])

        split_outputs = []  # ordered list of output tensor names
        nodes_to_remove = []  # Split or Slice nodes to delete

        child = self._get_child_node(conv_node)
        if child is not None and child.op_type == "Split":
            # Pattern A: Conv → Split
            num_splits = len(child.output)
            try:
                if self._get_attr(child, "axis").i != 1:
                    return False
            except ValueError:
                return False
            split_outputs = list(child.output)
            nodes_to_remove = [child]
        else:
            # Pattern B: Conv → Slice, Slice, ... (torch.chunk export)
            # This pattern happens when the replace_slice_with_split has not been run
            slice_nodes = [n for n in consumers if n.op_type == "Slice"]
            if len(slice_nodes) < 2:
                return False
            # All consumers of the conv output must be Slices (no extra users)
            if len(consumers) != len(slice_nodes):
                return False
            # Verify equal-sized chunks along axis 1
            slice_info = []
            for sn in slice_nodes:
                try:
                    starts = self._get_constant(sn.input[1])[0]
                    ends = self._get_constant(sn.input[2])[0]
                    axis = self._get_constant(sn.input[3])[0]
                except (ValueError, IndexError):
                    return False
                if axis != 1:
                    return False
                slice_info.append((starts, ends, sn))
            slice_info.sort(key=lambda x: x[0])
            chunk_size = slice_info[0][1] - slice_info[0][0]
            if any(e - s != chunk_size for s, e, _ in slice_info):
                return False
            num_splits = len(slice_info)
            split_outputs = [sn.output[0] for _, _, sn in slice_info]
            nodes_to_remove = [sn for _, _, sn in slice_info]

        if num_splits < 2 or out_ch % num_splits != 0:
            return False
        if max_splits is not None and num_splits > max_splits:
            return False

        chunk = out_ch // num_splits
        if min_chunk_size is not None and chunk < min_chunk_size:
            return False

        graph = self._graph

        bias_init = None
        bias = None
        if len(conv_node.input) >= 3 and conv_node.input[2] != "":
            bias_init = self._get_initializer(conv_node.input[2])
            if bias_init is not None:
                bias = onnx.numpy_helper.to_array(bias_init)

        for i in range(num_splits):
            suffix = f"_{chr(ord('a') + i)}"
            w_name = weights_init.name + suffix
            graph.initializer.append(onnx.numpy_helper.from_array(weights[i * chunk : (i + 1) * chunk], w_name))
            inputs = [conv_node.input[0], w_name]
            if bias is not None:
                assert bias_init is not None
                b_name = bias_init.name + suffix
                graph.initializer.append(onnx.numpy_helper.from_array(bias[i * chunk : (i + 1) * chunk], b_name))
                inputs.append(b_name)

            new_conv = onnx.helper.make_node(
                "Conv",
                inputs=inputs,
                outputs=[split_outputs[i]],
                name=(conv_node.name or "") + f"_split{suffix}",
            )
            for attr in conv_node.attribute:
                new_attr = onnx.AttributeProto()
                new_attr.CopyFrom(attr)
                new_conv.attribute.append(new_attr)
            graph.node.insert(list(graph.node).index(conv_node), new_conv)

        graph.node.remove(conv_node)
        for n in nodes_to_remove:
            graph.node.remove(n)
        # print(f"split_gated_conv: split Conv '{conv_node.name}' ({out_ch} ch) into {num_splits} ({chunk} ch each)")
        return True


def convert_io_to_nhwc(
    model: onnx.ModelProto,
    input_names: tuple[str, ...] | None = None,
    output_names: tuple[str, ...] | None = None,
) -> None:
    graph = model.graph
    if input_names is None:
        input_names = tuple(value.name for value in graph.input)
    if output_names is None:
        output_names = tuple(value.name for value in graph.output)
    selected_inputs = [value for value in graph.input if value.name in input_names]
    selected_outputs = [value for value in graph.output if value.name in output_names]
    if not selected_inputs and not selected_outputs:
        return
    for value in (*selected_inputs, *selected_outputs):
        dimensions = value.type.tensor_type.shape.dim
        if len(dimensions) != 4 or any(not dim.HasField("dim_value") or dim.dim_value <= 0 for dim in dimensions):
            raise ValueError(f"Layout conversion requires a static rank-4 tensor: {value.name}")
    graph_input_names = {value.name for value in graph.input}
    for value in graph.output:
        if value.name in graph_input_names and (value.name in input_names) != (value.name in output_names):
            raise ValueError(f"Shared input/output tensor {value.name!r} must have the same layout on both ports")

    initializers = (*graph.initializer, *(value.values for value in graph.sparse_initializer))
    initializer_names = {value.name for value in initializers}
    for value in selected_inputs:
        if value.name in initializer_names:
            raise ValueError(f"Layout conversion does not support inputs with initializer defaults: {value.name}")
    if any(
        attribute.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
        for node in graph.node
        for attribute in node.attribute
    ):
        raise ValueError("Layout conversion does not support nested graphs")

    used_names = {value.name for value in (*graph.input, *graph.output, *graph.value_info, *initializers)}
    for node in graph.node:
        used_names.update((node.name, *node.input, *node.output))

    def unique_name(prefix):
        name = prefix
        suffix = 0
        while name in used_names:
            suffix += 1
            name = f"{prefix}_{suffix}"
        used_names.add(name)
        return name

    renamed = {}
    for value in (*selected_inputs, *selected_outputs):
        if value.name not in renamed:
            renamed[value.name] = unique_name(f"{value.name}_layout_nchw")
    for node in graph.node:
        for names in (node.input, node.output):
            for index, name in enumerate(names):
                names[index] = renamed.get(name, name)
    for value in (*initializers, *graph.value_info):
        value.name = renamed.get(value.name, value.name)

    existing_value_info = {value.name for value in graph.value_info}
    input_transposes = []
    output_transposes = []
    for values, is_input in ((selected_inputs, True), (selected_outputs, False)):
        for value in values:
            internal_name = renamed[value.name]
            if internal_name not in existing_value_info:
                internal_value = graph.value_info.add()
                internal_value.CopyFrom(value)
                internal_value.name = internal_name
                existing_value_info.add(internal_name)
            shape = [dim.dim_value for dim in value.type.tensor_type.shape.dim]
            for dimension, index in zip(value.type.tensor_type.shape.dim, (0, 2, 3, 1), strict=True):
                dimension.dim_value = shape[index]
            if not is_input and value.name in graph_input_names:
                continue
            transpose = onnx.helper.make_node(
                "Transpose",
                inputs=[value.name if is_input else internal_name],
                outputs=[internal_name if is_input else value.name],
                name=unique_name(f"{value.name}_layout_transpose"),
                perm=[0, 3, 1, 2] if is_input else [0, 2, 3, 1],
            )
            (input_transposes if is_input else output_transposes).append(transpose)

    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend([*input_transposes, *nodes, *output_transposes])

    onnx.checker.check_model(model)


def _qdq_fp32_node_block_list(model: onnx.ModelProto) -> list[str]:
    """Names of QDQ nodes and the interior ops between DequantizeLinear and QuantizeLinear that must stay FP32."""
    graph = model.graph
    used_names = {node.name for node in graph.node if node.name}
    for i, node in enumerate(graph.node):
        if not node.name:
            name = f"{node.op_type}_{i}"
            while name in used_names:
                name += "_"
            node.name = name
            used_names.add(name)

    producers = {output: node for node in graph.node for output in node.output}
    const_vals = {init.name for init in graph.initializer} | {
        output for node in graph.node if node.op_type == "Constant" for output in node.output
    }
    dq_outputs = {output for node in graph.node if node.op_type == "DequantizeLinear" for output in node.output}
    fp32_vals = set(dq_outputs)

    # Forward fixed point from DequantizeLinear, stopping at unquantized parameterized layers so
    # separate QDQ spans cannot leak FP32 through intermediate FP16 layers.
    _PARAMETERIZED_OPS = frozenset(
        {"QuantizeLinear", "DequantizeLinear", "Conv", "ConvTranspose", "Gemm", "MatMul", "Gather"}
    )
    cand_interior: set[str] = set()
    changed = True
    while changed:
        changed = False
        for node in graph.node:
            if node.name in cand_interior:
                continue
            if node.op_type == "Conv":
                is_qdq_conv = len(node.input) >= 2 and node.input[0] in dq_outputs and node.input[1] in dq_outputs
                if not is_qdq_conv:
                    continue
            elif node.op_type in _PARAMETERIZED_OPS:
                continue
            else:
                inputs = [inp for inp in node.input if inp]
                if not inputs or not any(inp in fp32_vals for inp in inputs):
                    continue
                if not all(inp in fp32_vals or inp in const_vals for inp in inputs):
                    continue
            cand_interior.add(node.name)
            fp32_vals.update(node.output)
            changed = True

    # Keep only candidate interior nodes that feed a QuantizeLinear (leaving float span exits FP16).
    interior: set[str] = set()
    stack = [node for node in graph.node if node.op_type == "QuantizeLinear"]
    while stack:
        cur = stack.pop()
        for inp in cur.input:
            prev = producers.get(inp)
            if prev is not None and prev.name in cand_interior and prev.name not in interior:
                interior.add(prev.name)
                stack.append(prev)

    blocked = interior | {node.name for node in graph.node if node.op_type in ("QuantizeLinear", "DequantizeLinear")}
    for node in graph.node:
        if node.name in blocked:
            for inp in node.input:
                prev = producers.get(inp)
                if prev is not None and prev.op_type == "Constant":
                    blocked.add(prev.name)
    return sorted(blocked)


def convert_to_fp16_preserving_qdq(model: onnx.ModelProto) -> onnx.ModelProto:
    """Converts non-quantized ops and I/O to FP16 while keeping QDQ spans unbroken in FP32."""
    import warnings

    from onnxconverter_common import float16

    warnings.filterwarnings("ignore", category=UserWarning, module="onnxconverter_common.float16")

    if not any(node.op_type == "QuantizeLinear" for node in model.graph.node):
        return float16.convert_float_to_float16(model)

    blocked = set(_qdq_fp32_node_block_list(model))
    # onnxconverter_common.float16 assumes initializers are not in value_info; if shape inference populated
    # value_info for initializers, it converts blocked-node initializers (weights/scales) to FP16 + Cast.
    init_names = {init.name for init in model.graph.initializer}
    kept_vi = [vi for vi in model.graph.value_info if vi.name not in init_names]
    if len(kept_vi) != len(model.graph.value_info):
        del model.graph.value_info[:]
        model.graph.value_info.extend(kept_vi)
    pre_existing_cast_outputs = {o for n in model.graph.node if n.op_type == "Cast" for o in n.output}
    model = float16.convert_float_to_float16(model, node_block_list=sorted(blocked))

    # Collapse fan-out Cast(FP32->FP16) -> Cast(FP16->FP32) pairs inserted between blocked FP32 QDQ nodes.
    graph = model.graph
    producers = {output: node for node in graph.node for output in node.output}

    def cast_target(node: onnx.NodeProto | None) -> int | None:
        if node is None or node.op_type != "Cast":
            return None
        for attr in node.attribute:
            if attr.name == "to":
                return attr.i
        return None

    rewire: dict[str, str] = {}
    for node in graph.node:
        if cast_target(node) != onnx.TensorProto.FLOAT or node.output[0] in pre_existing_cast_outputs:
            continue
        src = producers.get(node.input[0])
        if src is None or cast_target(src) != onnx.TensorProto.FLOAT16 or src.output[0] in pre_existing_cast_outputs:
            continue
        origin = producers.get(src.input[0])
        if origin is not None and origin.name in blocked:
            rewire[node.output[0]] = src.input[0]

    if rewire:
        for node in graph.node:
            for k, name in enumerate(node.input):
                if name in rewire:
                    node.input[k] = rewire[name]
        while True:
            used = {o.name for o in graph.output} | {inp for n in graph.node for inp in n.input}
            dead = [n for n in graph.node if n.op_type == "Cast" and all(o not in used for o in n.output)]
            if not dead:
                break
            for node in dead:
                graph.node.remove(node)

    return model


def align_uint8_input_casts_to_fp16(model: onnx.ModelProto) -> None:
    """Fix Cast(uint8 -> fp32) left feeding fp16 ops by onnxconverter_common.float16."""
    uint8_inputs = {inp.name for inp in model.graph.input if inp.type.tensor_type.elem_type == onnx.TensorProto.UINT8}
    for node in model.graph.node:
        if node.op_type == "Cast" and node.input and node.input[0] in uint8_inputs:
            for attr in node.attribute:
                if attr.name == "to" and attr.i == onnx.TensorProto.FLOAT:
                    attr.i = onnx.TensorProto.FLOAT16
