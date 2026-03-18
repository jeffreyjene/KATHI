import rclpy
from rclpy.node import Node
from std_msgs.msg import String

import json
import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import pyrealsense2 as rs


CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella",
    "handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite",
    "baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
    "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich",
    "orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
    "potted plant","bed","dining table","toilet","tv","laptop","mouse","remote",
    "keyboard","cell phone","microwave","oven","toaster","sink","refrigerator",
    "book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
]


class YoloNode(Node):
    def __init__(self):
        super().__init__('yolo_node')

        self.pub = self.create_publisher(String, '/detections', 10)

        # TensorRT
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        engine_path = "/home/jeffreyjene/yolov8n.engine"

        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine = runtime.deserialize_cuda_engine(f.read())

        self.trt_context = self.engine.create_execution_context()

        self.input_shape = (1, 3, 640, 640)
        self.output_shape = (1, 84, 8400)

        self.d_input = cuda.mem_alloc(int(np.prod(self.input_shape)) * np.float32().nbytes)
        self.d_output = cuda.mem_alloc(int(np.prod(self.output_shape)) * np.float32().nbytes)

        self.bindings = [int(self.d_input), int(self.d_output)]

        # RealSense
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self.pipeline.start(config)

        self.timer = self.create_timer(0.05, self.loop)

        self.get_logger().info("TensorRT engine loaded")
        self.get_logger().info("RealSense camera started")
        self.get_logger().info("YOLO node started successfully 🚀")

    def preprocess(self, frame):
        h, w, _ = frame.shape

        scale = min(640 / w, 640 / h)
        nw, nh = int(w * scale), int(h * scale)

        resized = cv2.resize(frame, (nw, nh))

        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        top = (640 - nh) // 2
        left = (640 - nw) // 2

        canvas[top:top+nh, left:left+nw] = resized

        img = canvas[:, :, ::-1]
        img = img.transpose(2, 0, 1)
        img = np.ascontiguousarray(img).astype(np.float32) / 255.0

        return np.expand_dims(img, axis=0), scale, left, top

    def postprocess(self, output, scale, pad_x, pad_y):
        output = output[0]

        if output.shape[0] == 8400:
            output = output.T

        boxes = output[:4, :]
        scores = output[4:, :]

        class_ids = np.argmax(scores, axis=0)
        confidences = scores[class_ids, np.arange(scores.shape[1])]

        mask = confidences > 0.3

        boxes = boxes[:, mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        detections = []

        for i in range(boxes.shape[1]):
            x, y, bw, bh = boxes[:, i]

            x1 = int((x - bw/2 - pad_x) / scale)
            y1 = int((y - bh/2 - pad_y) / scale)
            x2 = int((x + bw/2 - pad_x) / scale)
            y2 = int((y + bh/2 - pad_y) / scale)

            cls = int(class_ids[i])
            label = CLASSES[cls] if cls < len(CLASSES) else f"class_{cls}"

            detections.append({
                "class": label,
                "conf": float(confidences[i]),
                "x": x1,
                "y": y1,
                "w": x2 - x1,
                "h": y2 - y1
            })

        return detections

    def loop(self):
        frames = self.pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()

        if not color_frame:
            return

        frame = np.asanyarray(color_frame.get_data())

        inp, scale, pad_x, pad_y = self.preprocess(frame)

        cuda.memcpy_htod(self.d_input, inp)

        # 🔥 SAFE execution (works across TRT versions)
        self.trt_context.execute_v2(self.bindings)

        output = np.empty(self.output_shape, dtype=np.float32)
        cuda.memcpy_dtoh(output, self.d_output)

        detections = self.postprocess(output, scale, pad_x, pad_y)

        msg = String()
        msg.data = json.dumps(detections)
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = YoloNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()