"""Run a single-frame species classifier with TensorRT 10 on the Jetson."""
from pathlib import Path

import numpy as np
import pycuda.autoinit  # Establish the current device context for TensorRT and PyCUDA.
import pycuda.driver as cuda
import tensorrt as trt

from .images import prepare_frame, top_predictions


class SeenClassifier:
    def __init__(self, engine_path, labels_path):
        self.labels = Path(labels_path).read_text(encoding="utf-8-sig").splitlines()
        self.labels = [label.strip() for label in self.labels]
        if not self.labels or not all(self.labels):
            raise ValueError("Expected one nonempty species label per line")

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        data = Path(engine_path).read_bytes()
        # Ultralytics may prepend a length-prefixed JSON header to a TensorRT plan.
        header_size = int.from_bytes(data[:4], "little")
        if 0 < header_size < len(data) - 4 and data[4:5] == b"{":
            data = data[4 + header_size:]
        self.engine = self.runtime.deserialize_cuda_engine(data)
        if self.engine is None:
            raise ValueError(f"Cannot load TensorRT engine {engine_path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Cannot create TensorRT execution context")
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected one image input and one class-score output")
        image, scores = inputs[0], outputs[0]
        shape = (1, 3, 224, 224)
        if tuple(self.engine.get_tensor_shape(image)) != shape:
            if not self.context.set_input_shape(image, shape):
                raise ValueError(f"Engine does not accept {shape} RGB input")
        output_shape = tuple(self.context.get_tensor_shape(scores))
        if output_shape not in {(1, len(self.labels)), (len(self.labels),)}:
            raise ValueError(f"Output shape {output_shape} does not match {len(self.labels)} labels")

        self.input_dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(image)))
        output_dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(scores)))
        for name, dtype in ((image, self.input_dtype), (scores, output_dtype)):
            if dtype not in (np.float16, np.float32) or self.engine.get_tensor_format(name) != trt.TensorFormat.LINEAR:
                raise ValueError(f"Expected a linear FP16 or FP32 tensor for {name}")

        self.stream = cuda.Stream()
        self.host_input = cuda.pagelocked_empty(shape, self.input_dtype)
        self.host_output = cuda.pagelocked_empty(output_shape, output_dtype)
        self.device_input = cuda.mem_alloc(self.host_input.nbytes)
        self.device_output = cuda.mem_alloc(self.host_output.nbytes)
        for name, buffer in ((image, self.device_input), (scores, self.device_output)):
            if not self.context.set_tensor_address(name, int(buffer)):
                raise RuntimeError(f"Cannot bind TensorRT tensor {name}")

    def classify_frame(self, frame):
        """Classify one OpenCV BGR frame. Reuse this instance for successive frames."""
        np.copyto(self.host_input, prepare_frame(frame, self.input_dtype))
        cuda.memcpy_htod_async(self.device_input, self.host_input, self.stream)
        if not self.context.execute_async_v3(self.stream.handle):
            raise RuntimeError("TensorRT inference failed")
        cuda.memcpy_dtoh_async(self.host_output, self.device_output, self.stream)
        self.stream.synchronize()
        return top_predictions(self.host_output, self.labels)
